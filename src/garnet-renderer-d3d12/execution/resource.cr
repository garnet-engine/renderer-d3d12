module Garnet::D3D12::Execution
  abstract class Resource
    getter device : Device
    @released = false

    def initialize(@device)
    end

    def closed? : Bool
      @released || device.closed?
    end

    abstract def close
  end

  # A default-heap buffer holding vertex or index data.
  class Buffer < Resource
    getter size : UInt64
    getter handle : DX::Resource
    getter address : UInt64

    def initialize(device, @handle, @size)
      super(device)
      @address = @handle.gpu_virtual_address
    end

    def close
      return if @released
      @released = true
      device.retire(@handle)
    end
  end

  # A default-heap read/write storage buffer for compute shaders.
  class StorageBuffer < Resource
    getter size : UInt64
    getter handle : DX::Resource
    property state : DX::ResourceStates

    def initialize(device, @handle, @size, @state)
      super(device)
    end

    def close
      return if @released
      @released = true
      device.retire(@handle)
    end
  end

  # A committed 2D texture: sampled images, render targets and depth
  # buffers. The device tracks its resource state; between operations
  # sampled textures rest in `AllShaderResource`.
  class Texture < Resource
    getter width : Int32
    getter height : Int32
    getter handle : DX::Resource
    # Resource format (typeless for depth buffers).
    getter format : DX::Format
    # Allocated mip levels; the shader resource view covers all of them.
    getter levels : Int32
    getter samples : Int32
    property state : DX::ResourceStates
    # Slots in the device's CPU descriptor heaps, or -1.
    getter srv : Int32
    property rtv : Int32 = -1
    property dsv : Int32 = -1

    def initialize(device, @handle, @format, @width, @height, @state, @srv, @levels = 1, @samples = 1)
      super(device)
    end

    def depth? : Bool
      @format.r32_typeless?
    end

    def close
      return if @released
      @released = true
      device.release_texture(self)
    end
  end

  # Wrapper distinguishing a UAV storage texture binding from a sampled texture.
  record StorageTexture, texture : Texture
end
