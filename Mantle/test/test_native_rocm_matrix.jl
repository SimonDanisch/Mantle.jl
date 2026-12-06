using Test, Mantle
import Shaders
import KernelInterface as KI
include(joinpath(@__DIR__, "testbackend.jl"))

const NATIVE_MATRIX_U4 = NTuple{4,VecElement{UInt32}}

# Native representation tests: FP32 accumulators loaded through packed UInt32
# staging and logical Float16 arithmetic stored through FP32 registers.
function native_packed_accumulator(out, packed)
    sh = KI.localmemory(NATIVE_MATRIX_U4,Val((65,)))
    for i in KI.get_local_id(Int32).x:Int32(32):Int32(65)
        @inbounds sh[i] = packed[i]
    end
    KI.barrier()
    m = Shaders.coopmat_load(Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator},sh,Int32(2),Int32(4))
    copyto!(out,Int32(1),Int32(16),m)
    return nothing
end

function native_half_arithmetic(out, a, b)
    mt = Shaders.AcceleratedMatrix{Float16,16,16,Shaders.Accumulator}
    x = Shaders.coopmat_load(mt,a,Int32(1),Int32(16))
    y = Shaders.coopmat_load(mt,b,Int32(1),Int32(16))
    z = Shaders.coopmat_mul(Shaders.coopmat_add(x,y),y)
    f = convert(Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator},z)
    copyto!(out,Int32(1),Int32(16),f)
    return nothing
end

function native_contract_checks(d)
    @testset "Native matrix representation contracts" begin
        source = Float32.(1:260) ./ 17f0
        packed = Mantle.devicearray(d,collect(reinterpret(NATIVE_MATRIX_U4,source)))
        output = Mantle.devicearray(d,fill(-1f0,16,16))
        KI.@launch d numgroups=1 workgroupsize=32 native_packed_accumulator(output,packed)
        KI.synchronize(d)
        @test vec(Array(output)) == source[5:260]
        a = Float16.(range(0.7,1.3,length=256))
        b = Float16.(range(1.3,1.7,length=256))
        ad,bd = Mantle.devicearray(d,a),Mantle.devicearray(d,b)
        KI.@launch d numgroups=1 workgroupsize=32 native_half_arithmetic(output,ad,bd)
        KI.synchronize(d)
        @test vec(Array(output)) == Float32.(Float16.(Float16.(a .+ b) .* b))
    end
end

let d = Mantle.Device(TESTBACKEND)
    if Mantle.syncbackend(d) isa Mantle.ROCmAPI
        @testset "Native ROCm allocation alignment" begin
            storage = Mantle.devicearray(d, zeros(Float32,256))
            @test Mantle.basealignment(storage) >= 16
            aligned = reshape(storage,128,2)
            @test Mantle.basealignment(aligned) >= 16
            offset = reshape(view(storage,2:129),128,1)
            @test Mantle.basealignment(offset) == 4
        end
        Mantle.caps(d).coopmat && native_contract_checks(d)
        include(joinpath(@__DIR__, "native_rocm_barrier_contracts.jl"))
        NativeROCmBarrierContracts.check_runtime(d)
        # Defined once, in `Main`, by `runtests.jl`; included here only when this file
        # runs on its own.
        isdefined(Main, :ROCmCaptureTests) ||
            Base.include(Main, joinpath(@__DIR__, "test_rocm_capture_contract.jl"))
        Main.ROCmCaptureTests.gpu(d)
        isdefined(Main, :NativeMappedStoreTests) ||
            Base.include(Main, joinpath(@__DIR__, "native_mapped_store.jl"))
        Main.NativeMappedStoreTests.gpu(d)
    end
end
