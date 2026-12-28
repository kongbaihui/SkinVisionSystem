{
  description = "SkinVision development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    {
      devShells = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          wheelLibs = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
            pkgs.glib
            pkgs.libGL
          ];
          setup = pkgs.writeShellScriptBin "skinvision-setup" ''
            set -euo pipefail
            python -m pip --require-virtualenv install torch==2.4.1 torchvision==0.19.1 \
              --index-url https://download.pytorch.org/whl/cpu
            python -m pip --require-virtualenv install -r requirements/dev.txt
            npm --prefix frontend ci
          '';
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.python312
              pkgs.nodejs_22
              setup
            ];

            shellHook = ''
              export LD_LIBRARY_PATH="${wheelLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              export SKINVISION_PDF_FONT="''${SKINVISION_PDF_FONT:-${pkgs.wqy_zenhei}/share/fonts/wqy-zenhei.ttc}"
              if [ ! -f .venv/bin/activate ]; then
                ${pkgs.python312}/bin/python -m venv .venv
                echo "Run skinvision-setup to install CPU, training, test and frontend dependencies."
              fi
              source .venv/bin/activate
            '';
          };
        }
      );
    };
}
