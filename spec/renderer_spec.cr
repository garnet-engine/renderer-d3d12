require "spec"
require "../src/garnet-renderer-d3d12"
require "garnet-graphics-testing"

alias G = Garnet::Graphics

class CountedSource < Garnet::Content::Source
  getter opens = 0
  getter readers = [] of IO

  def open : IO
    @opens += 1
    io = IO::Memory.new(Bytes[255, 0, 0, 128], false)
    @readers << io
    io
  end
end

def pixel(image, x, y)
  values = image.pixels.to_a
  values[(y * image.width + x) * 4, 4]
end

describe Garnet::D3D12::Renderer do
  it "builds full mip chains on the CPU that minify a checkerboard to grey" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      size = 256
      m = Garnet::Math::Mat4
      {G::ColorSpace::Linear, G::ColorSpace::SRGB}.each do |space|
        bytes = Bytes.new(size * size * 4) { |i| i % 4 == 3 || (i // 4 % size + i // 4 // size).even? ? 255_u8 : 0_u8 }
        texture = G::Texture.new(G::Image.new(size, size, bytes, color_space: space), mipmaps: true)
        renderer.prepare(texture).levels.should eq(9)
        draw = G::Draw3D.new(G::Mesh3D::PLANE, m.identity.translate(-1_f32, 1_f32, -2_f32).scale(2_f32, 2_f32, 1_f32),
          material: G::Material3D.new(texture: texture, sampler: G::Sampler3D.trilinear, unlit: true))
        image = renderer.readback(renderer.render(G::Frame3D.new([draw], m.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32), G::RenderTarget.new(12, 12))))
        Array(Int32).new(144) { |i| image.pixels[i * 4].to_i }.each(&.should(be_close(128, 3)))
      end
      renderer.max_anisotropy.should eq(16)
      renderer.wireframe_lines?.should be_true
    ensure
      renderer.close
    end
  end

  it "picks WARP when GARNET_D3D12_WARP=1" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      renderer.warp?.should be_true if ENV["GARNET_D3D12_WARP"]? == "1"
      renderer.device_name.should_not be_empty
    ensure
      renderer.close
    end
  end

  it "uploads a StreamingTexture's latest published pixels once per revision" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      stream = G::StreamingTexture.new(1, 1, color_space: G::ColorSpace::Linear)
      target = G::RenderTarget.new(4, 4)
      stream.update(Bytes[255, 0, 0, 255])
      first = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(stream.region))], target)
      pixel(renderer.readback(first), 2, 2).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      native = renderer.prepare(stream.texture)
      native.stream_revision.should eq(stream.revision)
      stream.write(&.copy_from(Bytes[0, 255, 0, 255]))
      second = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(stream.region))], target)
      pixel(renderer.readback(second), 2, 2).should eq([0_u8, 255_u8, 0_u8, 255_u8])
      renderer.prepare(stream.texture).should be(native)
      renderer.cached_texture_count.should be > 0
    ensure
      renderer.close
    end
  end

  it "prepares once, releases readers and retains native output across eviction" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      source = CountedSource.new
      info = G::ImageInfo.new(1, 1, color_space: G::ColorSpace::Linear)
      texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
      source.opens.should eq(0)
      native = texture.to_gpu(renderer)
      texture.to_gpu(renderer).same?(native).should be_true
      source.opens.should eq(1)
      source.readers.all?(&.closed?).should be_true
      draw = G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(G::TextureRegion.new(texture)))
      output = renderer.render([draw], G::RenderTarget.new(8, 8))
      output.resource.source.should be_a(G::NativeTextureSource)
      pixel(renderer.readback(output), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      held = output.to_gpu(renderer)
      renderer.evict
      output.to_gpu(renderer).same?(held).should be_true
      reused = renderer.render([G::Draw.new(Garnet::Graphics::Testing.quad, G::Material.new(G::TextureRegion.new(output)))], G::RenderTarget.new(8, 8))
      pixel(renderer.readback(reused), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      blank = renderer.render([] of G::Draw, G::RenderTarget.new(8, 8))
      pixel(renderer.readback(blank), 4, 4).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      pixel(renderer.readback(output), 4, 4).should eq([128_u8, 0_u8, 0_u8, 128_u8])
      renderer.collect
      other = Garnet::D3D12::Renderer.new
      begin
        expect_raises(G::IncompatibleDevice) { output.to_gpu(other) }
      ensure
        other.close
      end
    ensure
      renderer.close
    end
    renderer.close
    expect_raises(Exception, /closed/) { renderer.render([] of G::Draw, G::RenderTarget.new(1, 1)) }
  end

  it "shares unchanged mesh streams and respects padded top-left image rows" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      image = G::Image.new(1, 2, Bytes[255, 0, 0, 255, 9, 9, 9, 9, 0, 0, 255, 255, 9, 9, 9, 9], row_stride: 8)
      texture = G::Texture.new(image)
      mesh = Garnet::Graphics::Testing.quad
      draw = G::Draw.new(mesh, G::Material.new(G::TextureRegion.new(texture)))
      result = renderer.readback(renderer.render([draw], G::RenderTarget.new(8, 8)))
      pixel(result, 4, 0).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(result, 4, 7).should eq([0_u8, 0_u8, 255_u8, 255_u8])
      renderer.cached_stream_count.should eq(3)
      draw.mesh = mesh.with_positions(G::Stream(Float32).new(mesh.positions.map { |v| v * 0.5_f32 }))
      result = renderer.readback(renderer.render([draw], G::RenderTarget.new(8, 8)))
      pixel(result, 0, 0).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      renderer.cached_stream_count.should eq(4)
    ensure
      renderer.close
    end
  end
end

class TruncatedSource < Garnet::Content::Source
  getter readers = [] of IO

  def open : IO
    io = IO::Memory.new(Bytes[1, 2], false)
    @readers << io
    io
  end
end

describe "Direct3D 12 failure recovery" do
  it "closes failed readers, leaves no cached texture and accepts the next render" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      source = TruncatedSource.new
      info = G::ImageInfo.new(1, 1)
      texture = G::Texture.new(G::TextureResource.new(info, source, G::RGBA8Decoder.new(info)))
      expect_raises(IO::EOFError) { texture.to_gpu(renderer) }
      source.readers.all?(&.closed?).should be_true
      renderer.cached_texture_count.should eq(0)
      expect_raises(Exception, /limit/) do
        renderer.render([] of G::Draw, G::RenderTarget.new(16385, 1))
      end
      output = renderer.render([] of G::Draw, G::RenderTarget.new(2, 2))
      pixel(renderer.readback(output), 0, 0).should eq([0_u8, 0_u8, 0_u8, 0_u8])
      renderer.close
      expect_raises(Exception, /closed/) { output.to_gpu(renderer) }
    ensure
      renderer.close
    end
  end
end

describe "Direct3D 12 3D multisampling" do
  it "multisamples 3D frames at 4x and resolves depth for SSAO, edge lines and soft depth" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      matrix = Garnet::Math::Mat4
      stream = G::Stream(Float32)
      channel = ->(image : G::Image, offset : Int32) do
        (0...image.height).flat_map { |y| (0...image.width).map { |x| image.pixels[y * image.row_stride + x * 4 + offset].to_i } }
      end
      ortho = matrix.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32)
      tilted = matrix.identity.translate(0_f32, 0_f32, -2_f32).rotate_z(0.37_f32).translate(-0.5_f32, 0.5_f32, 0_f32)
      quad = G::Draw3D.new(G::Mesh3D::PLANE, tilted, material: G::Material3D.new(unlit: true))
      hard, smooth = {1, 4}.map do |msaa|
        channel.call(renderer.readback(renderer.render(G::Frame3D.new([quad], ortho, G::RenderTarget.new(32, 32, msaa: msaa)))), 3)
      end
      hard.all? { |alpha| alpha == 0 || alpha == 255 }.should be_true
      smooth.count { |alpha| 0 < alpha < 255 }.should be > 20
      smooth.zip(hard).count { |multi, single| (multi == 0 || multi == 255) && multi != single }.should eq(0)

      # SSAO and edge lines over a floor meeting a wall read a resolve of the multisampled depth.
      eye = Garnet::Math::Vec3.new(0_f32, 1.5_f32, 1_f32)
      camera = matrix.perspective((Math::PI / 3).to_f32, 1_f32, 0.2_f32, 30_f32) *
               matrix.look_at(eye, Garnet::Math::Vec3.new(0_f32, -0.5_f32, -4_f32), Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      indices = G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
      floor = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, -1_f32, 2_f32, -8_f32, -1_f32, 2_f32]), indices)
      wall = G::Mesh3D.new(stream.new([-8_f32, -1_f32, -4_f32, 8_f32, -1_f32, -4_f32, 8_f32, 5_f32, -4_f32, -8_f32, 5_f32, -4_f32]), indices)
      white = G::Material3D.new(unlit: true)
      scene = [G::Draw3D.new(floor, material: white), G::Draw3D.new(wall, material: white)]
      ssao = G::SSAO3D.new(radius: 1.5_f32, intensity: 1.1_f32, bias: 0.03_f32, samples: 12)
      edges = G::Edges3D.new(contour_pixels: 1, crease_pixels: 1, crease_angle: 45)
      single, multi = {1, 4}.map do |msaa|
        frame = G::Frame3D.new(scene, camera, G::RenderTarget.new(48, 48, msaa: msaa), Garnet::Color::BLACK, eye: eye, ssao: ssao, edges: edges)
        channel.call(renderer.readback(renderer.render(frame)), 0)
      end
      multi.min.should be < 200
      multi[48 * 6 + 24].should be > 240
      (single.zip(multi).sum { |low, high| (low - high).abs } / single.size.to_f).should be < 8.0

      # A soft blended quad feathers where it meets an opaque ramp, from resolved scene depth.
      ramp = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -2_f32, 2_f32, -2_f32, -8_f32, 2_f32, 2_f32, -8_f32, -2_f32, 2_f32, -2_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32), unlit: true))
      soft = G::Draw3D.new(G::Mesh3D.new(stream.new([-2_f32, -2_f32, -3_f32, 2_f32, -2_f32, -3_f32, 2_f32, 2_f32, -3_f32, -2_f32, 2_f32, -3_f32]), indices),
        material: G::Material3D.new(tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), alpha: :blend, unlit: true, soft_depth: 2_f32))
      feathered = channel.call(renderer.readback(renderer.render(G::Frame3D.new([ramp, soft], matrix.orthographic(4_f32, 4_f32, 0.1_f32, 20_f32),
        G::RenderTarget.new(64, 64, msaa: 4), Garnet::Color::BLACK))), 0)
      feathered[64 * 32 + 13].should be < 60
      feathered[64 * 32 + 54].should eq(255)
    ensure
      renderer.close
    end
  end

  it "clips nested rectangular drawings with hardware scissor without scratch targets" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      renderer.transient_active_limit = 0_i64
      red = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)))
      end
      stops = [G::GradientStop.new(0_f32, Garnet::Color.new(0_f32, 0_f32, 1_f32, 1_f32)),
               G::GradientStop.new(1_f32, Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32))]
      grad = G::LinearGradient.new(0_f32, 0_f32, 24_f32, 0_f32, stops)
      bg = G::Drawing.record do |canvas|
        canvas.scale(24_f32, 24_f32)
        canvas.draw_mesh(G::Drawing::QUAD, G::Material.new(G::TextureRegion.new(G::Drawing.white), gradient: grad))
      end
      inner = G::RectangleClipOp.new(red, G::RectangleClip.new(12_f32, 12_f32), Garnet::Math::Mat4.identity.translate(8_f32, 6_f32))
      outer = G::RectangleClipOp.new(G::Drawing.adopt([inner.as(G::DrawingOp)]), G::RectangleClip.new(16_f32, 16_f32), Garnet::Math::Mat4.identity)
      drawing = G::Drawing.adopt([G::PictureOp.new(bg).as(G::DrawingOp), outer.as(G::DrawingOp)])
      image = renderer.readback(renderer.render(drawing, G::RenderTarget.new(24, 24), samples: 1))
      pixel(image, 10, 10).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(image, 15, 15).should eq([255_u8, 0_u8, 0_u8, 255_u8])
      pixel(image, 18, 10)[0].should eq(0_u8)
      pixel(image, 2, 2)[2].should be > 150_u8
    ensure
      renderer.close
    end
  end
end
