# The native ROCm matrix lowering addresses global memory in 64 bits. Its offsets and
# strides were Int32, so a tile more than 2^31 bytes into a buffer (a 32768^2 Float32
# matrix past its first half) wrapped to an address before the buffer. Workgroup
# memory is 32-bit addressed and keeps Int32 arithmetic.
#
# Host arithmetic on pointer values: needs AMDGPU loaded, not a device.
module NativeROCmAddressWidth
using Test, Mantle
import Core: LLVMPtr

function cpu()
    ext = Base.get_extension(Mantle, :MantleROCmExt)
    ext === nothing && error("load AMDGPU before the ROCm address width contract")
    AS = ext.AMDGPU.AS
    @testset "ROCm matrix addresses past 2^31 bytes" begin
        global_ptr = reinterpret(LLVMPtr{Float32,AS.Global}, UInt(0))
        @test ext.indextype(global_ptr) === Int64
        # The tile at one-based element offset 2^29 + 1 starts 2^31 bytes in, whatever
        # integer type the offset arrives in.
        @test UInt(ext.wmma3_ptr(global_ptr, 2^29 + 1)) == UInt(2)^31
        @test UInt(ext.wmma3_ptr(global_ptr, Int32(2^29) + Int32(1))) == UInt(2)^31
        @test UInt(ext.wmma3_ptr(global_ptr, UInt32(2^30) + UInt32(1))) == UInt(2)^32
        # Column 15 of a tile whose leading dimension is 2^28 elements: 15 * 2^30 bytes.
        stride = 2^28 % ext.indextype(global_ptr)
        i = ext.wmma3_index(Int32(0), Int32(15), stride, ext.WMMA3.ColMajor)
        @test UInt(ext.scalarpointer(global_ptr, i)) == UInt(15) * UInt(2)^30

        local_ptr = reinterpret(LLVMPtr{Float16,AS.Local}, UInt(0))
        @test ext.indextype(local_ptr) === Int32
        @test UInt(ext.wmma3_ptr(local_ptr, 1025)) == UInt(2048)
    end
    return nothing
end

end
