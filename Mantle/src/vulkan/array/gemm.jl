# LavaArray multiplication selects a provider or the generic strided kernel.

function LinearAlgebra.mul!(C::LavaArray{T,2}, A::AbstractVecOrMat,
                            B::AbstractVecOrMat, α::Number, β::Number) where {T<:Number}
    M, K = size(A, 1), size(A, 2)
    N = size(B, 2)
    size(B, 1) == K && size(C) == (M, N) ||
        throw(DimensionMismatch("mul!: $(size(C)) = $(size(A)) * $(size(B))"))
    return array_mul!(C, A, B, T(α), T(β))
end


# Matrix-vector product: the N == 1 case of the same strided kernel.
function LinearAlgebra.mul!(C::LavaArray{T,1}, A::AbstractVecOrMat,
                            B::AbstractVector, α::Number, β::Number) where {T<:Number}
    M, K = size(A, 1), size(A, 2)
    length(B) == K && length(C) == M ||
        throw(DimensionMismatch("mul!: $(size(C)) = $(size(A)) * $(size(B))"))
    return array_mul!(C, A, B, T(α), T(β))
end

# Disambiguate against the dense methods above; GPUArrays' own Diagonal methods
# do the work, including scaling and dimension checks, reached through `invoke`.
function LinearAlgebra.mul!(C::LavaArray{T,2},
                            D::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Union{AbstractGPUArray,
                                     Adjoint{S, <:AbstractGPUArray{S}},
                                     Transpose{S, <:AbstractGPUArray{S}}},
                            α::Number, β::Number) where {T<:Number, S}
    return invoke(LinearAlgebra.mul!,
                  Tuple{AbstractGPUVecOrMat, Diagonal{<:Any, <:AbstractGPUArray},
                        typeof(B), Number, Number},
                  C, D, B, α, β)
end

function LinearAlgebra.mul!(C::LavaArray{T,2},
                            A::Union{AbstractGPUArray,
                                     Adjoint{S, <:AbstractGPUArray{S}},
                                     Transpose{S, <:AbstractGPUArray{S}}},
                            D::Diagonal{<:Any, <:AbstractGPUArray},
                            α::Number, β::Number) where {T<:Number, S}
    return invoke(LinearAlgebra.mul!,
                  Tuple{AbstractGPUVecOrMat, typeof(A),
                        Diagonal{<:Any, <:AbstractGPUArray}, Number, Number},
                  C, A, D, α, β)
end

function LinearAlgebra.mul!(C::LavaArray{T,2},
                            A::Diagonal{<:Any, <:AbstractGPUArray},
                            B::Diagonal{<:Any, <:AbstractGPUArray},
                            α::Number, β::Number) where {T<:Number}
    return invoke(LinearAlgebra.mul!,
                  Tuple{AbstractGPUArray, Diagonal{<:Any, <:AbstractGPUArray},
                        Diagonal{<:Any, <:AbstractGPUArray}, Number, Number},
                  C, A, B, α, β)
end

"""
    coopmat_gemm_available(ctx) -> Bool

Whether `ctx` runs the cooperative-matrix GEMM: the Float16 `GEMM_TILE` shape
and a 32-lane subgroup, native or pinned by `get_compute_pipeline`. The kernel
indexes subgroups as `lane ÷ 32`; on an unpinned wave64 device it writes half
the output tile and leaves the rest zero without error. Otherwise `mul!` uses
the generic array product, which is correct at any subgroup width.
"""
function coopmat_gemm_available(ctx::LavaDevice)
    coopmat_shape(ctx, Float16, GEMM_TILE, GEMM_TILE, GEMM_TILE) &&
        (device_subgroup_size(ctx) == COOPMAT_SUBGROUP ||
         can_require_subgroup_size(ctx, COOPMAT_SUBGROUP))
end
