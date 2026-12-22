import type { WebGLAccumulationTarget } from "./webgl_accumulation_target";
import { WebGLShaderProgram } from "./webgl_shader_program";
import fragmentShader from "./shaders/synthetic_resolve_frag.glsl";
import vertexShader from "./shaders/fullscreen_vert.glsl";

export class WebGLResolvePass {
  private readonly gl_: WebGL2RenderingContext;
  private readonly program_: WebGLShaderProgram;
  private readonly vertexArray_: WebGLVertexArrayObject;

  constructor(gl: WebGL2RenderingContext) {
    this.gl_ = gl;
    this.program_ = new WebGLShaderProgram(gl, vertexShader, fragmentShader);

    const vertexArray = gl.createVertexArray();
    if (!vertexArray) {
      this.program_.dispose();
      throw new Error("Failed to create resolve vertex array");
    }
    this.vertexArray_ = vertexArray;
  }

  public render(
    target: WebGLAccumulationTarget,
    uniforms: Record<string, number | number[]>
  ) {
    const gl = this.gl_;
    target.textureUnits.forEach((unit, i) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, target.textures[i]);
    });

    this.program_.use();
    this.program_.setUniform("u_accumSampler", target.textureUnits[0]);
    this.program_.setUniform("u_extraSampler", target.textureUnits[1]);
    for (const name of this.program_.uniformNames) {
      if (name in uniforms) this.program_.setUniform(name, uniforms[name]);
    }

    gl.bindVertexArray(this.vertexArray_);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
