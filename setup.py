"""Embed canonical configuration files without duplicating them in Git."""
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPresets(build_py):
    def run(self):
        super().run()
        dest = Path(self.build_lib) / "loc3d/resources/configs"
        for config in sorted(Path("configs").rglob("*")):
            if config.is_file() and config.suffix in {".yaml", ".json", ".txt", ".list", ".csv"}:
                target = dest / config.relative_to("configs")
                self.mkpath(str(target.parent))
                self.copy_file(str(config), str(target))


setup(cmdclass={"build_py": BuildPresets})
