{ pkgs }:
let
  python = pkgs.python312;
  inherit (pkgs.stdenv.hostPlatform) isLinux;
  runtimeLibs = with pkgs; [
    stdenv.cc.cc.lib
    zlib
    zstd
    libGL
    libGLU
    libx11
    libxcursor
    libxi
    libxinerama
    freetype
    fontconfig
  ];
in
pkgs.mkShell {
  packages = [
    python
  ]
  ++ (with pkgs; [
    uv
    ty
    ruff
    prek
  ])
  ++ pkgs.lib.optionals isLinux [
    pkgs.xvfb-run
  ];

  env = {
    UV_PYTHON = python.interpreter;
    UV_PYTHON_DOWNLOADS = "never";
  }
  // pkgs.lib.optionalAttrs isLinux {
    LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;
  };

  shellHook = ''
    unset PYTHONPATH
    ${pkgs.lib.optionalString isLinux ''
      export HSA_OVERRIDE_GFX_VERSION="''${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
    ''}
  '';
}
