module MantleFFTLExt

import FFTL
import KernelAbstractions as KA
import KernelInterface as KI
import Mantle
using LinearAlgebra: mul!

fftlplan(dev, ::Val{:fft}, dst, src) = FFTL.plan_ka(dev, real(eltype(src)), size(src), -1; region = 1:1)
fftlplan(dev, ::Val{:bfft}, dst, src) = FFTL.plan_ka(dev, real(eltype(src)), size(src), 1; region = 1:1)
fftlplan(dev, ::Val{:rfft}, dst, src) = FFTL.plan_ka_rfft(dev, eltype(src), size(src); region = 1:1)
fftlplan(dev, ::Val{:brfft}, dst, src) = FFTL.plan_ka_brfft(dev, eltype(dst), size(dst); region = 1:1)

function Mantle.fftl_transform!(transform::Val, dst, src)
    iszero(length(dst)) && return dst
    plan = fftlplan(KA.get_backend(src), transform, dst, src)
    return mul!(dst, plan, src)
end

# FFTL builds twiddle tables and may transform them during plan construction.
# Only applying the completed plan declares work in the graph.
mutable struct GraphBackend{G} <: KA.Backend
    graph::G
    name::String
    recording::Bool
    passes::Int
    unpack::Union{Nothing,Tuple{Any,Any}}
end

KA.allocate(backend::GraphBackend, T::Type, dims::Tuple; kwargs...) =
    KA.allocate(backend.graph.dev, T, dims; kwargs...)
KA.synchronize(backend::GraphBackend) = KA.synchronize(backend.graph.dev)

struct GraphOperand{T,N,A,B<:GraphBackend} <: AbstractArray{T,N}
    resource::A
    backend::B
    input::Bool
end
GraphOperand(resource, backend, input) =
    GraphOperand{eltype(resource),ndims(resource),typeof(resource),typeof(backend)}(resource, backend, input)
Base.size(x::GraphOperand) = size(x.resource)

fftarg(x) = x
fftarg(x::GraphOperand) = x.resource

function record!(backend::GraphBackend, kernel, args, ndrange; group = nothing)
    backend.passes += 1
    Mantle.dispatch!(backend.graph, kernel, map(fftarg, args), ndrange;
                     group, name = "$(backend.name).$(backend.passes)")
    return nothing
end

struct BoundKernel{K}
    kernel::K
end
(kernel::BoundKernel)(::Mantle.Device) = kernel.kernel
(kernel::BoundKernel)(::Mantle.Device, group) = kernel.kernel

# KA sends keyword calls to launch_tuple directly. Intercept that same entry
# for the recording backend before KA tries to launch on it.
Core.kwcall(kwargs::NamedTuple, kernel::KA.Kernel{<:GraphBackend}, args::Vararg{Any,N}) where {N} =
    run_kernel!(kernel, args; kwargs...)

function run_kernel!(kernel::KA.Kernel{<:GraphBackend,WS,ND,F}, args; ndrange, workgroupsize = nothing) where {WS,ND,F}
    backend = KA.backend(kernel)
    dev = backend.graph.dev
    bound = KA.Kernel{typeof(dev),WS,ND,F}(dev, kernel.f)
    if backend.recording
        record!(backend, BoundKernel(bound), args, ndrange; group = workgroupsize)
    else
        bound(args...; ndrange, workgroupsize)
    end
    return nothing
end

function scale_fft!(out, src, scale)
    i = KI.get_global_id().x
    i <= length(out) && (@inbounds out[i] = scale * src[i])
    return nothing
end

function Base.copyto!(dst::GraphOperand, src::GraphOperand)
    record!(dst.backend, scale_fft!, (dst, src, one(eltype(dst))), length(dst))
    return dst
end

function pack_real!(packed, real_values)
    i = KI.get_global_id().x
    i <= length(packed) && (@inbounds packed[i] = complex(real_values[2i - 1], real_values[2i]))
    return nothing
end

function unpack_real!(real_values, packed)
    i = KI.get_global_id().x
    if i <= length(packed)
        @inbounds begin
            z = packed[i]
            real_values[2i - 1] = real(z)
            real_values[2i] = imag(z)
        end
    end
    return nothing
end

# FFTL views even real lines as a complex interleave. A graph transient has
# no backing array at declaration time, so record the interleave explicitly.
function Base.reinterpret(::Type{Complex{T}}, x::GraphOperand{T}) where {T<:AbstractFloat}
    backend = x.backend
    dims = (size(x, 1) ÷ 2, Base.tail(size(x))...)
    packed = Mantle.Transient.Buffer(backend.graph, Complex{T}, dims)
    if x.input
        record!(backend, pack_real!, (packed, x), length(packed))
    else
        backend.unpack = (x, packed)
    end
    return GraphOperand(packed, backend, x.input)
end

function Mantle.fftl_dispatch!(g::Mantle.Graph, transform::Val, dst, src;
                               scale::Real = 1, name::AbstractString = "fft")
    iszero(length(dst)) && return dst
    backend = GraphBackend(g, String(name), false, 0, nothing)
    plan = fftlplan(backend, transform, dst, src)
    backend.recording = true
    mul!(GraphOperand(dst, backend, false), plan, GraphOperand(src, backend, true))
    if backend.unpack !== nothing
        out, packed = backend.unpack
        record!(backend, unpack_real!, (out, packed), length(packed))
    end
    if !isone(scale)
        record!(backend, scale_fft!, (dst, dst, convert(real(eltype(dst)), scale)), length(dst))
    end
    return dst
end

end
