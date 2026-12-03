require "spec"
require "../src/garnet-renderer-d3d12"
require "garnet-renderer-gl"
require "garnet-platform-glfw"
require "garnet-graphics-testing"
require "./support/material_scenes"

private alias PG = Garnet::Graphics

private def assert_pixels_close(a, b)
  left = PG::Testing.bytes(a)
  right = PG::Testing.bytes(b)
  left.size.should eq(right.size)
  # Fixed-point sRGB/filter/blend rounding may differ by a channel unit.
  maximum = left.zip(right).max_of { |x, y| (x.to_i - y.to_i).abs }
  maximum.should be <= 2
end

# At most *far_share* of the channels may differ from *reference* by more
# than 12, and the mean difference must stay within 1.5: the tolerance the
# shared Materials3D references allow every backend.
private def assert_scene_close(name : String, pixels : Bytes, reference : Bytes, far_share : Float64)
  pixels.size.should eq(reference.size)
  differences = pixels.map_with_index { |value, index| (value.to_i - reference[index].to_i).abs }
  far = differences.count { |difference| difference > 12 }
  mean = differences.sum / differences.size.to_f
  fail "#{name}: #{far} channels differ by more than 12 (mean #{mean.round(3)})" if far > differences.size * far_share
  fail "#{name}: mean channel difference #{mean.round(3)} exceeds 1.5" if mean > 1.5
  pixels.any? { |value| value > 40 }.should be_true
end

describe "OpenGL / Direct3D 12 primitive parity" do
  it "renders the same rotated atlas, tint, filtering, transform and nested GPU output" do
    Garnet::Platform::GLFWHost.open(32, 24, "Backend parity", visible: false) do |_host|
      gl = Garnet::OpenGL::Renderer.new
      d3d12 = Garnet::D3D12::Renderer.new
      begin
        draws = PG::Testing.draws
        target = PG::RenderTarget.new(32, 24)
        gl_output = gl.render(draws, target)
        d3d12_output = d3d12.render(draws, target)
        assert_pixels_close(gl.readback(gl_output), d3d12.readback(d3d12_output))
        # Each backend samples its own output, without CPU readback/re-upload.
        gl_nested = gl.render([PG::Draw.new(PG::Testing.quad, PG::Material.new(PG::TextureRegion.new(gl_output)))], target)
        d3d12_nested = d3d12.render([PG::Draw.new(PG::Testing.quad, PG::Material.new(PG::TextureRegion.new(d3d12_output)))], target)
        assert_pixels_close(gl.readback(gl_nested), d3d12.readback(d3d12_nested))
        expect_raises(PG::IncompatibleDevice) { gl_output.to_gpu(d3d12) }
        expect_raises(PG::IncompatibleDevice) { d3d12_output.to_gpu(gl) }
      ensure
        d3d12.close
        gl.close
      end
    end
  end

  it "renders lit, shadowed 3D frames with SSAO and edge lines like OpenGL" do
    Garnet::Platform::GLFWHost.open(32, 24, "Backend parity", visible: false) do |_host|
      gl = Garnet::OpenGL::Renderer.new
      d3d12 = Garnet::D3D12::Renderer.new
      begin
        MaterialScenes.parity_frames.each do |name, frame|
          pixels = MaterialScenes.pixels(d3d12.readback(d3d12.render(frame)))
          reference = MaterialScenes.pixels(gl.readback(gl.render(frame)))
          assert_scene_close(name, pixels, reference, 0.02)
        end
      ensure
        d3d12.close
        gl.close
      end
    end
  end
end

describe "Direct3D 12 Materials3D references" do
  {1 => {"", 0.01}, 4 => {".msaa4", 0.025}}.each do |msaa, (suffix, far_share)|
    it "renders every built-in Materials3D program like the shared #{msaa}x reference image" do
      renderer = Garnet::D3D12::Renderer.new
      begin
        MaterialScenes.scenes.each do |name, draws|
          pixels = MaterialScenes.pixels(renderer.readback(renderer.render(MaterialScenes.frame(draws, msaa))))
          reference = File.read(File.join(MaterialScenes::FIXTURES, "#{name}#{suffix}.rgba")).to_slice
          assert_scene_close("#{name}#{suffix}", pixels, reference, far_share)
        end
      ensure
        renderer.close
      end
    end
  end
end
