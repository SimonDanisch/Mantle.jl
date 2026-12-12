function fftl_transform! end
function fftl_dispatch! end

function require_fftl()
    Base.get_extension(@__MODULE__, :MantleFFTLExt) === nothing &&
        throw(ArgumentError("load FFTL to use Mantle's Fourier transforms"))
    return nothing
end

"""
    fft!(dst, src; inverse = false)

Compute batched FFTs along the first axis using FFTL. The inverse is unnormalised.
"""
function fft!(dst::AbstractGPUArray{ComplexF32}, src::AbstractGPUArray{ComplexF32};
              inverse::Bool = false)
    size(dst) == size(src) || throw(DimensionMismatch("FFT input and output shapes must match"))
    require_fftl()
    return fftl_transform!(inverse ? Val(:bfft) : Val(:fft), dst, src)
end

fft(src::AbstractGPUArray{ComplexF32}; inverse::Bool = false) =
    fft!(similar(src), src; inverse)
fftany!(dst, src; inverse::Bool = false) = fft!(dst, src; inverse)

rfftshape(src) = (size(src, 1) ÷ 2 + 1, Base.tail(size(src))...)

"""
    rfft!(dst, src)

Compute the non-redundant half of each real FFT along the first axis using FFTL.
"""
function rfft!(dst::AbstractGPUArray{ComplexF32}, src::AbstractGPUArray{Float32})
    shape = rfftshape(src)
    size(dst, 1) == first(shape) && length(dst) == prod(shape) ||
        throw(DimensionMismatch("real FFT output needs $(shape) bins"))
    require_fftl()
    fftl_transform!(Val(:rfft), reshape(dst, shape), src)
    return dst
end

rfft(src::AbstractGPUArray{Float32}) = rfft!(similar(src, ComplexF32, rfftshape(src)), src)

function fftany_dispatch!(g, dst, src; inverse::Bool = false, name::AbstractString = "fft")
    size(dst) == size(src) || throw(DimensionMismatch("FFT input and output shapes must match"))
    require_fftl()
    return fftl_dispatch!(g, inverse ? Val(:bfft) : Val(:fft), dst, src; name)
end

function rfft_dispatch!(g, dst, src; scale::Real = 1f0, name::AbstractString = "rfft")
    size(dst) == rfftshape(src) || throw(DimensionMismatch("real FFT output needs $(rfftshape(src)) bins"))
    require_fftl()
    return fftl_dispatch!(g, Val(:rfft), dst, src; scale, name)
end

function irfft_dispatch!(g, dst, src; scale::Real = 1f0, name::AbstractString = "irfft")
    size(src) == rfftshape(dst) || throw(DimensionMismatch("inverse real FFT input needs $(rfftshape(dst)) bins"))
    require_fftl()
    return fftl_dispatch!(g, Val(:brfft), dst, src; scale, name)
end

"""
    stft_frames_kernel!(frames, x, window, Val(NFFT), hop, len, Val(CENTER))

Cut `x` into overlapping windowed frames, `(NFFT, T)`, ready for [`rfft!`](@ref).
`CENTER` matches `torch.stft(center=true)`: reflect-padded by `NFFT ÷ 2`, so
frame `t` is centred on sample `t * hop`. The reflection is computed per sample,
so no padded copy of the input exists.
"""
function stft_frames_kernel!(
        frames, x, window, ::Val{NFFT}, hop::Int, len::Int,
        ::Val{CENTER}) where {NFFT,CENTER}
    g = KI.get_global_id().x - 1
    g < length(frames) || return nothing
    i = g % NFFT                 # position within the frame
    t = g ÷ NFFT                 # which frame
    @inbounds begin
        p = t * hop + i - (CENTER ? NFFT ÷ 2 : 0)
        # Reflect at both ends without repeating the edge sample, as torch's
        # 'reflect' pad.
        if p < 0
            p = -p
        end
        if p >= len
            p = 2 * len - 2 - p
        end
        v = (p >= 0 && p < len) ? x[p + 1] : 0.0f0
        frames[g + 1] = v * window[i + 1]
    end
    return nothing
end

"""
    stft(x, nfft, hop, window; center = true) -> AbstractGPUArray{ComplexF32}

Short-time Fourier transform of a real signal, `(nfft ÷ 2 + 1, frames)`, matching
`torch.stft(x, nfft, hop, window=window, center=center, return_complex=true)`.
The FFT is provided by FFTL. Single channel only:
`x` is a vector, and a batched signal has to be looped.
"""
function stft(x::AbstractGPUArray{Float32}, nfft::Int, hop::Int,
              window::AbstractGPUArray{Float32}; center::Bool = true)
    length(window) == nfft || throw(DimensionMismatch(
        "stft: window has $(length(window)) samples, expected nfft = $nfft"))
    len = length(x)
    nframes = center ? len ÷ hop + 1 : (len - nfft) ÷ hop + 1
    nframes > 0 || throw(ArgumentError("stft: signal of $len samples is shorter than nfft = $nfft"))
    backend = get_backend(x)
    frames = similar(x, Float32, nfft, nframes)
    kilaunch!(backend, stft_frames_kernel!, frames, x, window, Val(nfft), hop, len,
              Val(center); ndrange = nfft * nframes)
    return rfft(frames)
end

"""
    hannwindow(backend, n; periodic = true) -> AbstractGPUArray{Float32}

The Hann window `torch.hann_window` produces. Periodic by default, as an STFT
wants; a symmetric window shifts every bin slightly.
"""
function hannwindow(backend, n::Int; periodic::Bool = true)
    d = periodic ? n : n - 1
    h = Float32[0.5f0 * (1 - cospi(Float32(2 * k / d))) for k in 0:(n - 1)]
    w = KernelAbstractions.allocate(backend, Float32, n)
    copyto!(w, h)
    return w
end
