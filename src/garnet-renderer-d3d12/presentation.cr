module Garnet::D3D12
  # A swapchain the renderer presents into, such as platform-glfw-d3d12's
  # `D3D12Presenter`, created on the renderer's device and queue (see
  # `Renderer#device` and `Renderer#queue`).
  #
  # Per present the renderer calls `#begin_frame`, draws into the current
  # `#back_buffer` through `#render_target_view` (moving it from `Present`
  # to `RenderTarget` and back), submits that on its queue, then calls
  # `#present`.
  module Presentation
    # Resizes the swapchain to *width* × *height* when needed and waits
    # until the current back buffer is free. Returns `false` when there is
    # nothing to draw (a minimised window).
    abstract def begin_frame(width : Int, height : Int) : Bool

    # The back buffer the next frame renders into.
    abstract def back_buffer : ::D3D12::Resource

    # Render target view of `#back_buffer`, in `#view_format`.
    abstract def render_target_view : ::D3D12::CPUDescriptorHandle

    # The format of the render target views. The renderer's linear output
    # is encoded on write, so an sRGB view (`R8G8B8A8UnormSrgb`) shows the
    # same colors as the other backends.
    abstract def view_format : ::D3D12::Format

    # Shows the back buffer. Returns `false` when the window is occluded.
    abstract def present : Bool

    # Whether presentation waits for vertical blank.
    abstract def vsync? : Bool

    # :ditto:
    abstract def vsync=(vsync : Bool)
  end
end
