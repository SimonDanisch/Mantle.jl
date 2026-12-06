# Mantle.jl

**One Julia API for the whole GPU.**

Run compute, real-time graphics, and ray tracing in the same GPU graph. Write your kernels and shaders in Julia, then run the same application code across AMD, NVIDIA, Intel, and Apple GPUs.

[Documentation](Mantle/docs/index.md) · [API guide](Mantle/docs/api-guide.md) · [Examples](Mantle/examples/) · [WebGPU preview](#webgpu-preview) · [Compute! Paris talk](https://pretalx.com/compute-paris-2026/talk/E9QM8U/)

[![Six RayMakie renders show light bending around a black hole and revealing the far side of its accretion disk](Mantle/docs/assets/showcase/raymakie-black-hole.png)](https://makie.org/website/blogposts/raytracing/)

A custom medium written in Julia bends light around a black hole. Julia compiles that physics directly into the GPU path tracer alongside built-in materials. The same extension mechanism lets you define your own materials, media, and integrators. [RayMakie](https://makie.org/website/blogposts/raytracing/) · [Black hole demo source](https://github.com/SimonDanisch/RayDemo/blob/main/BlackHole/black_hole.jl)

## What Mantle does

- **Put simulation, rendering, and inference in one graph.** A compute pass can write geometry or image data that the next pass uses directly on the GPU. The Compute! Paris whirlpool demo combined a fluid simulation with RayMakie path tracing.
- **Record GPU work and replay it.** Mantle uses the graph’s resource dependencies to schedule passes and reuse temporary GPU memory across them.
- **Use the features your device exposes.** Mantle targets Vulkan through Lava.jl on AMD, NVIDIA, and Intel, and Metal on Apple GPUs. ROCm compute is available through an optional extension. Mantle selects native features and available fallbacks using device capabilities.

## WebGPU preview

Mantle is bringing the same Julia compute and graphics API to the browser. The experimental backend runs GPU passes in a Bonito session and uses Lava to compile Julia kernels and shaders to WGSL. Try it with a browser that exposes a WebGPU adapter in a secure context. [Mantle WebGPU preview](https://github.com/SimonDanisch/Mantle.jl/pull/7)

The companion previews bring path-traced viewports to the browser and run selected inference workloads on the browser's GPU. [RayMakie preview](https://github.com/MakieOrg/Makie.jl/pull/5929) · [MantleToolbox preview](https://github.com/SimonDanisch/MantleToolbox.jl/pull/3)

## Built with Mantle

### MantleToolbox.jl

GPU algorithms and model runners for Julia, including image filtering, meshing, speech, text, and 3D reconstruction. At Compute! Paris, the same one-click SAM 2 workload ran on five GPUs from AMD, NVIDIA, and Apple. [MantleToolbox](https://github.com/SimonDanisch/MantleToolbox.jl)

![SAM 2 selects a fox from a single click and produces a cutout](Mantle/docs/assets/showcase/mantle-toolbox-sam2.jpg)

![A generated apple image followed by three RayMakie views of the mesh reconstructed with Hunyuan3D](Mantle/docs/assets/showcase/mantle-toolbox-hunyuan3d.jpg)

*One-click segmentation with SAM 2, and an image reconstructed with Hunyuan3D and rendered with RayMakie.*

### VideoEditor.jl

A GPU-accelerated video editor built with Makie. Edit footage and keyframe live [Makie](https://makie.org/website/) scenes on the same timeline. Mantle is used for workloads such as motion analysis and video matting. [VideoEditor.jl](https://github.com/SimonDanisch/VideoEditor.jl)

![VideoEditor shows a 3D scene, editable object parameters, and keyframes on the timeline](Mantle/docs/assets/showcase/videoeditor-scene.png)

## Try it

Mantle is in active development and requires Julia 1.12 or later. Clone the repository, start Julia with `julia --project=Mantle` from the checkout, and run `using Pkg; Pkg.instantiate()`. The repository holds two packages: `Mantle` and `Shaders`, the device vocabulary every backend lowers.

This graph runs two Julia kernels and keeps the intermediate buffer on the device.

```julia
using Mantle
using KernelAbstractions: @kernel, @index, @Const

@kernel function scale!(dst, @Const(src), factor)
    i = @index(Global, Linear)
    @inbounds dst[i] = factor * src[i]
end

dev = Mantle.Device()
graph = Mantle.Graph(dev)
input = Mantle.Buffer(dev, Float32[1, 2, 3, 4])
scratch = Mantle.Transient.Buffer(graph, Float32, 4)
output = Mantle.Buffer(dev, zeros(Float32, 4))

Mantle.dispatch!(graph, scale!, (scratch, input, 2f0), 4; name = "scale by two")
Mantle.dispatch!(graph, scale!, (output, scratch, 3f0), 4; name = "scale by three")
plan = Mantle.record!(Mantle.Plan(graph))
Mantle.run!(plan)
Mantle.waitfor!(plan)
Array(Mantle.storage(output))  # Float32[6, 12, 18, 24]
```
