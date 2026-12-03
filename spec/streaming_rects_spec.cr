require "spec"
require "../src/garnet-renderer-d3d12"

private alias G = Garnet::Graphics

private def stream_quad : G::Mesh
  G::Mesh.new(
    G::Stream(Float32).new([-1_f32, 1_f32, -1_f32, -1_f32, 1_f32, 1_f32, 1_f32, -1_f32]),
    G::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32]),
    G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 2_u32, 1_u32, 3_u32]))
end

private def stream_pixel(image : G::Image, x : Int32, y : Int32) : Array(UInt8)
  start = y * image.row_stride + x * 4
  Array(UInt8).new(4) { |i| image.pixels[start + i] }
end

private def solid(width : Int32, height : Int32, rgba : Tuple(UInt8, UInt8, UInt8, UInt8), stride : Int32 = width * 4) : Bytes
  bytes = Bytes.new(stride * height)
  height.times { |y| width.times { |x| 4.times { |i| bytes[y * stride + x * 4 + i] = rgba[i] } } }
  bytes
end

STREAM_RED   = [255_u8, 0_u8, 0_u8, 255_u8]
STREAM_GREEN = [0_u8, 255_u8, 0_u8, 255_u8]
STREAM_BLUE  = [0_u8, 0_u8, 255_u8, 255_u8]

# Draws a StreamingTexture through *render* (draws to pixels) while
# updating rectangles of it.
private def check_streaming_rects(render : Array(G::Draw) -> G::Image) : Nil
  stream = G::StreamingTexture.new(8, 4, color_space: G::ColorSpace::Linear)
  draws = [G::Draw.new(stream_quad, G::Material.new(stream.region))]
  stream.update(solid(8, 4, {255_u8, 0_u8, 0_u8, 255_u8}))
  stream_pixel(render.call(draws), 4, 2).should eq(STREAM_RED)
  # A 3x2 rectangle from rows padded to 16 bytes.
  stream.update(G::PixelRect.new(2, 1, 3, 2), solid(3, 2, {0_u8, 255_u8, 0_u8, 255_u8}, 16), stride: 16)
  image = render.call(draws)
  {stream_pixel(image, 2, 1), stream_pixel(image, 4, 2)}.should eq({STREAM_GREEN, STREAM_GREEN})
  {stream_pixel(image, 1, 1), stream_pixel(image, 5, 2), stream_pixel(image, 3, 0), stream_pixel(image, 3, 3)}.should eq({STREAM_RED, STREAM_RED, STREAM_RED, STREAM_RED})
  # Two rectangles published between frames both reach the GPU copy.
  stream.update(G::PixelRect.new(7, 3, 1, 1), solid(1, 1, {0_u8, 0_u8, 255_u8, 255_u8}))
  stream.update(G::PixelRect.new(0, 0, 1, 1), solid(1, 1, {0_u8, 0_u8, 255_u8, 255_u8}))
  image = render.call(draws)
  {stream_pixel(image, 7, 3), stream_pixel(image, 0, 0), stream_pixel(image, 3, 2), stream_pixel(image, 6, 3)}.should eq({STREAM_BLUE, STREAM_BLUE, STREAM_GREEN, STREAM_RED})
  # A whole update replaces everything again.
  stream.update(solid(8, 4, {0_u8, 0_u8, 255_u8, 255_u8}))
  stream_pixel(render.call(draws), 3, 2).should eq(STREAM_BLUE)
end

describe "Direct3D 12 StreamingTexture rectangles" do
  it "uploads updated rectangles of a streaming texture" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      target = G::RenderTarget.new(8, 4)
      check_streaming_rects(->(draws : Array(G::Draw)) { renderer.readback(renderer.render(draws, target)) })
    ensure
      renderer.close
    end
  end
end
