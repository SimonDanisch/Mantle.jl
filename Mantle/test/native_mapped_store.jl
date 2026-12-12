module NativeMappedStoreTests
using Test, Mantle
import Shaders
import KernelInterface as KI

struct InputMap
    offset::Int32
end
@inline (m::InputMap)(r,c)=m.offset+r+Int32(16)*c
struct OutputMap
    fragment::Int32
    offset::Int32
    row_stride::Int32
    column_stride::Int32
end
@inline (m::OutputMap)(r,c)=m.offset+(Int32(4)*c+m.fragment)*m.row_stride+r*m.column_stride
struct OutputMask
    fragment::Int32
    rows::Int32
    columns::Int32
end
@inline (m::OutputMask)(r,c)=Int32(4)*c+m.fragment<m.rows && r<m.columns

# Proven: pass the caller's ProvenVectorBundle, for cases that satisfy it.
struct BundleKernel{Logical,Shared,Proven} <: Function end
@inline function (::BundleKernel{S,Shared,Proven})(C,A,offset,rs,cs,rows,columns) where {S,Shared,Proven}
    tid=(KI.get_local_id().x-1)%Int32
    output=if Shared
        scratch=KI.localmemory(eltype(C),Val((4096,)))
        for i in tid+Int32(1):Int32(32):Int32(4096)
            @inbounds scratch[i]=eltype(C)(-7)
        end
        KI.barrier(KI.LOCAL_MEM_FENCE)
        scratch
    else
        C
    end
    fragments=ntuple(Val(4)) do i
        Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{S,16,16,Shaders.Accumulator},pointer(A),InputMap(Int32(256*(i-1))))
    end
    maps=ntuple(i->OutputMap(Int32(i-1),offset,rs,cs),Val(4))
    masks=ntuple(i->OutputMask(Int32(i-1),rows,columns),Val(4))
    if Proven
        Shaders.coopmat_store_bundle_mapped(pointer(output),fragments,maps,masks,Shaders.ProvenVectorBundle())
    else
        Shaders.coopmat_store_bundle_mapped(pointer(output),fragments,maps,masks)
    end
    if Shared
        KI.barrier(KI.LOCAL_MEM_FENCE)
        for i in tid+Int32(1):Int32(32):Int32(4096)
            @inbounds C[i]=output[i]
        end
    end
    nothing
end

function gpu(d)
    @testset "Native mapped fragment copy $(typeof(d))" begin
        supported=Mantle.caps(d).mapped_matrix &&
            Mantle.supports(Mantle.caps(d),Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
        if !supported
            @test_skip supported
            return nothing
        end
        # Midpoints distinguish rounding before/after destination conversion,
        # including the NEW vector store of unrounded Float32 into Float16.
        values=Float32[(-1f0)^i*(1f0+Float32(mod(i,8))/2048f0+Float32(i÷256)/8f0+Float32(mod(i,256)÷8)/64f0) for i in 0:1023]
        a=KI.allocate(d,Float32,(1024,));copyto!(a,values)
        cases=((0,1,64,64,16),(1,1,64,64,16),(0,2,129,64,16),
               (0,1,65,64,16),(0,1,64,61,13),(1,2,129,61,13),(4,1,68,64,16))
        # The vector proof: unit row stride, a four-element aligned start and column
        # stride (the allocation is aligned) and no masked element.
        proven(offset,rs,cs,rows,columns)=rs==1 && offset%4==0 && cs%4==0 && (rows,columns)==(64,16)
        for T in (Float16,Float32), S in (Float16,Float32), shared in (false,true)
            c=KI.allocate(d,T,(4096,))
            for (offset,rs,cs,rows,columns) in cases, vector in (false,true)
                vector && !proven(offset,rs,cs,rows,columns) && continue
                fill!(c,T(-7))
                args=Int32.((offset,rs,cs,rows,columns))
                Mantle.kilaunch!(d,BundleKernel{S,shared,vector}(),c,a,args...;ndrange=32,workgroupsize=32)
                KI.synchronize(d)
                expected=fill(T(-7),4096)
                for f in 0:3,col in 0:15,row in 0:15
                    logicalrow=4col+f
                    if logicalrow<rows && row<columns
                        index=offset+logicalrow*rs+row*cs+1
                        expected[index]=T(S(values[256*f+row+16col+1]))
                    end
                end
                # The whole buffer comparison includes every padding/masked
                # sentinel, not just written values.
                @test Array(c)==expected
            end
        end
        @test Array(a)==values
    end
    nothing
end

# Reflection APIs deliberately disable GPU IR validation. Compile a validated
# GPU job before accepting instructions or resource measurements.
function cpu(;artifact_dir=nothing)
    gc=Mantle.GPUCompiler
    amd=Base.get_extension(Mantle,:MantleROCmExt).AMDGPU
    target=gc.GCNCompilerTarget(;dev_isa="gfx1151",features="+wavefrontsize32,-wavefrontsize64",maxthreads=32)
    config=gc.CompilerConfig(target,amd.Compiler.HIPCompilerParams(false,true,true);
        kernel=true,always_inline=true,validate=true,strip=true,only_entry=true)
    input=amd.ROCDeviceArray{Float32,1,amd.AS.Global}
    @testset "Mapped bundle validated native code" begin
        for T in (Float16,Float32), S in (Float16,Float32), shared in (false,true), vector in (false,true)
            output=amd.ROCDeviceArray{T,1,amd.AS.Global}
            tt=Tuple{output,input,Int32,Int32,Int32,Int32,Int32}
            world=Base.get_world_counter()
            job=gc.CompilerJob(gc.methodinstance(BundleKernel{S,shared,vector},tt,world),config,world)
            asm,ir=gc.JuliaContext() do ctx
                assembly,meta=gc.compile(:asm,job)
                llvm=string(meta.ir)
                gc.LLVM.dispose(meta.ir)
                assembly,llvm
            end
            @test !occursin("ijl_apply_generic",ir)
            @test !occursin(r"call.*(?:gpu_gc_pool_alloc|gpu_gc_big_alloc|gpu_malloc)",ir)
            if !shared
                @test occursin(T===Float16 ? "global_store_b64" : "global_store_b128",asm)
                # Proven: each of a lane's eight registers is one vector store, with no
                # run-time test and no scalar fallback.
                vectors=count(T===Float16 ? r"(?m)^\s*global_store_b64 " : r"(?m)^\s*global_store_b128 ",asm)
                scalars=count(r"(?m)^\s*global_store_(?:b16|d16_hi_b16|b32) ",asm)
                @test vector ? (vectors,scalars)==(8,0) : scalars>0
            end
            if artifact_dir!==nothing
                mkpath(artifact_dir)
                prefix=joinpath(artifact_dir,string(T,"-",S,"-",shared,"-",vector))
                write(prefix*".s",asm);write(prefix*".ll",ir)
            end
        end
    end
    nothing
end

end
