# Layout and accumulator primitives shared by the generated matrix products
# and the generic LinearAlgebra fallback.
const GEMM_TILE = 16
const COOPMAT_SUBGROUP = 32
const GemmV2 = NTuple{2,VecElement{Float16}}

"""Initialize an fp32 accumulator from zero or a row bias broadcast with stride 0,
loaded in its own element type before conversion. Stride-0 broadcast is tested,
not guaranteed by the specification."""
@inline accinit(::Nothing, ptr, off) = zero(AcceleratedMatrix{Float32,GEMM_TILE,GEMM_TILE,Accumulator})
@inline function accinit(bias, ptr, off)
    b = AcceleratedMatrix{eltype(bias),GEMM_TILE,GEMM_TILE,Accumulator}(ptr, off, 0)
    return convert(AcceleratedMatrix{Float32,GEMM_TILE,GEMM_TILE,Accumulator}, b)
end

"""Store an fp32 accumulator into C, converting once to its element type."""
@inline accstore!(C, off, ld, c::AcceleratedMatrix{Float32,GEMM_TILE,GEMM_TILE,Accumulator}) =
    accstore!(C, off, ld, c, identity)

"""Store a tile after conversion to eltype(C), then apply f per component.
That order preserves an exported graph's rounding between matmul and activation;
identity skips the component walk."""
@inline function accstore!(C, off, ld,
                           c::AcceleratedMatrix{Float32,GEMM_TILE,GEMM_TILE,Accumulator},
                           f::F) where {F}
    m = convert(AcceleratedMatrix{eltype(C),GEMM_TILE,GEMM_TILE,Accumulator}, c)
    if F !== typeof(identity)
        n = coopmat_length(AcceleratedMatrix{eltype(C),GEMM_TILE,GEMM_TILE,Accumulator})
        for i in Int32(0):(n - Int32(1))
            m = coopmat_setcomp(m, i, f(coopmat_getcomp(m, i)))
        end
    end
    copyto!(pointer(C), off, ld, m)
end

"""    gemmstrides(A) -> (base, offset, rowstride, colstride) | nothing

Describe a strided window: `A[i,j] == base[offset+(i-1)*rowstride+(j-1)*colstride]`.
Offset is 1-based; strides count elements. Backends describe dense arrays, core
unwraps strided views, and unrepresentable layouts return nothing for materialization."""
function gemmstrides(A::Union{PermutedDimsArray{<:Any,2,(2,1)},
                              LinearAlgebra.Transpose,LinearAlgebra.Adjoint{<:Real}})
    p = gemmstrides(parent(A))
    p === nothing ? nothing : (p[1], p[2], p[4], p[3])
end
gemmstrides(A::PermutedDimsArray{T,2,(1,2)}) where {T} = gemmstrides(parent(A))
# Complex adjoints also conjugate, which cannot be expressed by strides alone.


# AbstractGPUArray inherits DenseArray: its own linear indexing includes view offsets.
gemmstrides(A::AbstractGPUVecOrMat) = (A, 1, 1, size(A, 1))
gemmstrides(A::Base.ReshapedArray{T,2,<:AbstractGPUArray}) where {T} =
    (parent(A), 1, 1, size(A, 1))

gemmstrides(::AbstractArray) = nothing

# Declared resources are contiguous; placement resolves storage later.
# Their dense strides follow size without requiring a native array yet.
gemmstrides(x::Union{Buffer,TransientBuffer,ResourceView,BufferRange}) =
    (x, 1, 1, size(x, 1))

# Materialize layouts that gemmstrides cannot express. Use broadcast: generic
# copyto! on wrappers may scalar-index device arrays from the host.
function densify(a::AbstractArray)
    d = KernelAbstractions.allocate(KernelAbstractions.get_backend(a), eltype(a), size(a))
    d .= a
    return d
end

"""Allocate independent fp32 partial planes on C's device. Explicit partials
let a caller provide its own workspace; recorded programs retain their default."""
splitscratch(C, M::Int, N::Int, splitk::Int) =
    splitscratch(KernelAbstractions.get_backend(C), C, M, N, splitk)

function splitscratch(backend, C, M::Int, N::Int, splitk::Int)
    return KernelAbstractions.allocate(backend, Float32, M, N, splitk)
end

"""    gemmaccum(T) -> Type

Float16 destinations accumulate in Float32 and round once on store; other
destination types keep their precision."""
@inline gemmaccum(::Type{Float16}) = Float32
@inline gemmaccum(::Type{T}) where {T} = T

# The strided kernel covers small or ragged products and Float64/complex output.
# Operands are dense bases plus strides, so transposes need no copy.
function strided_gemm_kernel!(C, A, B, ::Val{K},
                                      co, cr, cc, ao, ar, ac, bo, br, bc,
                                      α, β, M, ntot) where {K}
    # Flat launch: an N-D `ndrange` is partitioned into N-D workgroups, so
    # consecutive lanes would stop walking consecutive memory.
    lin = KI.get_global_id().x
    if lin <= ntot
    i = (Int32(lin) - Int32(1)) % Int32(M) + Int32(1)
    j = (Int32(lin) - Int32(1)) ÷ Int32(M) + Int32(1)
    @inbounds begin
        # Float16 destinations reduce in Float32; round only once when storing C.
        T = gemmaccum(eltype(C))
        acc = zero(T)
        ai = ao + (i - 1) * ar
        bj = bo + (j - 1) * bc
        # Explicit unrolling avoids dependence on backend loop-unroll heuristics.
        k = 0
        while k + 4 <= K
            Base.Cartesian.@nexprs 4 d -> begin
                kd = k + (d - 1)
                acc = muladd(T(A[ai + kd * ac]), T(B[bj + kd * br]), acc)
            end
            k += 4
        end
        while k < K
            acc = muladd(T(A[ai + k * ac]), T(B[bj + k * br]), acc)
            k += 1
        end
        ci = co + (i - 1) * cr + (j - 1) * cc
        # `α`/`β` arrive in the destination's type; widen them so the epilogue
        # stays in the accumulator's precision, and convert once at the store.
        C[ci] = eltype(C)(iszero(β) ? acc * T(α) :
                          muladd(acc, T(α), T(C[ci]) * T(β)))
    end
    end
    return nothing
end

function array_mul_launch(C, A, B, α, β)
    c, a, b = map(gemmstrides, (C, A, B))
    any(isnothing, (c, a, b)) &&
        throw(ArgumentError("matrix multiplication requires dense storage or strided views"))
    M, K = size(A, 1), size(A, 2)
    N = size(B, 2)
    return ArrayLaunch(strided_gemm_kernel!,
        (c[1], a[1], b[1], Val(K), c[2], c[3], c[4],
         a[2], a[3], a[4], b[2], b[3], b[4], α, β, M, M * N), M * N, 256)
end

function array_mul!(C, A, B, α, β)
    length(C) == 0 && return C
    a = gemmstrides(A) === nothing ? densify(A) : A
    b = gemmstrides(B) === nothing ? densify(B) : B
    accelerated_mul!(C, a, b, α, β) === nothing || return C
    runlaunches!(KernelAbstractions.get_backend(C), (array_mul_launch(C, a, b, α, β),))
    return C
end

function array_mul_dispatch!(g, C, A, B, α, β; name)
    length(C) == 0 && return C
    dispatchlaunches!(g, (array_mul_launch(C, A, B, α, β),); name)
    return C
end
