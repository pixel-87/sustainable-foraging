{ pkgs }:
let
  pyproject = fromTOML (builtins.readFile ../pyproject.toml);
  ps = pkgs.python312Packages;
  # Upstream pettingzoo's check phase pulls in heavy optional env deps and broken pytest-markdown-docs
  pettingzoo = ps.pettingzoo.overridePythonAttrs {
    doCheck = false;
  };
in
ps.buildPythonPackage {
  pname = pyproject.project.name;
  version = pyproject.project.version;
  pyproject = true;

  src = pkgs.lib.fileset.toSource {
    root = ../.;
    fileset = pkgs.lib.fileset.unions [
      ../pyproject.toml
      ../README.md
      ../LICENSE
      ../MANIFEST.in
      ../sustainable_foraging
      ../tests
    ];
  };

  build-system = [
    ps.setuptools
    ps.wheel
  ];

  nativeBuildInputs = [
    ps.pythonRelaxDepsHook
  ];

  # nixpkgs ships pyglet 2.x while pyproject.toml pins pyglet<2 for the legacy OpenGL renderer
  pythonRelaxDeps = [
    "pyglet"
  ];

  dependencies = [
    ps.numpy
    ps.gymnasium
    ps.pyglet
    pettingzoo
  ];

  nativeCheckInputs = [
    ps.pytestCheckHook
  ];

  pytestFlags = [
    "tests"
  ];

  pythonImportsCheck = [
    "sustainable_foraging"
  ];

  meta = {
    description = pyproject.project.description;
    homepage = pyproject.project.urls.Homepage;
    license = pkgs.lib.licenses.asl20;
    maintainers = with pkgs.lib.maintainers; [ pixel-87 ];
  };
}
