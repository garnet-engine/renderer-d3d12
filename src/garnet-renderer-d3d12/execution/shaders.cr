module Garnet::D3D12::Execution
  # A root signature built from a program's `HLSL_REGISTERS`: one root
  # constant buffer view per `b` register, one descriptor table covering
  # `t0` up to the highest `t` register (gaps hold null views), and a
  # one-descriptor table per `s` register, so each distinct sampler needs
  # only one descriptor in the sampler heap.
  class RootLayout
    alias Register = Tuple(String, Symbol, Int32, Int32)

    getter signature : DX::RootSignature
    # Root parameter index of each `b` register.
    getter cbvs = {} of Int32 => Int32
    # Root parameter of the `t` table and its descriptor count (0 without one).
    getter srv_parameter = -1
    getter srv_count = 0
    # Root parameter of the `u` table and its descriptor count (0 without one).
    getter uav_parameter = -1
    getter uav_count = 0
    # Root parameter index of each `s` register.
    getter samplers = {} of Int32 => Int32

    def initialize(device : DX::Device, registers : Enumerable(Register),
                   static_samplers = [] of DX::StaticSamplerDesc,
                   flags : DX::RootSignatureFlags = DX::RootSignatureFlags::AllowInputAssemblerInputLayout)
      parameters = [] of DX::RootParameter
      registers.select { |register| register[1] == :cbv }.map(&.[2]).uniq!.sort!.each do |index|
        @cbvs[index] = parameters.size
        parameters << DX::RootParameter.cbv(index)
      end
      textures = registers.select { |register| register[1] == :srv }.map(&.[2])
      unless textures.empty?
        @srv_count = textures.max + 1
        @srv_parameter = parameters.size
        parameters << DX::RootParameter.table([DX::DescriptorRange.new(DX::DescriptorRangeType::Srv, @srv_count.to_u32, 0_u32)])
      end
      uavs = registers.select { |register| register[1] == :uav }.map(&.[2])
      unless uavs.empty?
        @uav_count = uavs.max + 1
        @uav_parameter = parameters.size
        parameters << DX::RootParameter.table([DX::DescriptorRange.new(DX::DescriptorRangeType::Uav, @uav_count.to_u32, 0_u32)])
      end
      registers.select { |register| register[1] == :sampler }.map(&.[2]).uniq!.sort!.each do |index|
        @samplers[index] = parameters.size
        parameters << DX::RootParameter.table([DX::DescriptorRange.new(DX::DescriptorRangeType::Sampler, 1_u32, index.to_u32)])
      end
      @signature = device.create_root_signature(DX::RootSignatureDesc.new(parameters, static_samplers, flags))
    end

    def close : Nil
      @signature.release
    end
  end

  # HLSL compilation with `D3DCompile`, cached for the process: compiled
  # bytecode does not depend on the device.
  module ShaderCache
    @@bytecode = {} of Tuple(String, String) => Bytes
    @@mutex = Mutex.new

    # DXBC for *source* (entry point `main`) compiled for *target*
    # (`vs_5_1` or `ps_5_1`).
    def self.compile(source : String, target : String, entry : String = "main") : Bytes
      key = {source, "#{target}:#{entry}"}
      @@mutex.synchronize do
        @@bytecode[key] ||= DX::Compiler.compile_bytes(source, entry, target)
      end
    rescue error : DX::CompileError
      raise Graphics::BackendError.new("HLSL compilation failed (#{target}): #{error.diagnostics}")
    end
  end

  # Shaders the renderer adds to the generated programs: presentation into
  # a swapchain back buffer and a resolve of multisampled depth.
  module InternalShaders
    # A triangle covering the viewport, with UVs from the top-left corner.
    FULLSCREEN = <<-HLSL
      struct Varyings { float4 position : SV_Position; float2 uv : TEXCOORD0; };

      Varyings vs_main(uint id : SV_VertexID) {
        Varyings output;
        float2 uv = float2((id << 1) & 2, id & 2);
        output.uv = uv;
        output.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
        return output;
      }

      Texture2D<float4> image : register(t0);
      SamplerState nearest : register(s0);

      float4 present_main(Varyings input) : SV_Target {
        return image.Sample(nearest, input.uv);
      }

      Texture2DMS<float> depthSamples : register(t1);

      float resolve_depth_main(Varyings input) : SV_Depth {
        return depthSamples.Load(int2(input.position.xy), 0);
      }
      HLSL

    PRESENT_REGISTERS       = [{"image", :srv, 0, 0}] of RootLayout::Register
    DOWNSAMPLE_REGISTERS    = [{"image", :srv, 0, 0}] of RootLayout::Register
    RESOLVE_DEPTH_REGISTERS = [{"depthSamples", :srv, 1, 0}] of RootLayout::Register
  end
end
