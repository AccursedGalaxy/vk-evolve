"""Compare all pinned cooperative integer matmul shaders without running a GPU."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PIN = "2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5"
PATCH = ROOT / "patches/llama.cpp/2a9fb59/llama-q6k-scale-prefetch.patch"
SHADERS = Path("ggml/src/ggml-vulkan/vulkan-shaders")


def compile_variant(source, flags, output):
    subprocess.run(["glslc", "-fshader-stage=compute", "--target-env=vulkan1.2",
                    *flags, source, "-o", output], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", output], check=True)
    return subprocess.check_output(["spirv-dis", output])


def check(source, tmp):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True)
    if revision.strip() != PIN or subprocess.check_output(
        ["git", "-C", source, "status", "--porcelain", "--", SHADERS, "tests/test-backend-ops"]
    ):
        sys.exit(f"Use a clean shader and test tree at {PIN}")
    subprocess.run(["git", "-C", source, "apply", "--check", PATCH], check=True)
    shutil.copytree(source / SHADERS, tmp / SHADERS)
    gemm = Path("tests/test-backend-ops/gemm.cpp")
    (tmp / gemm.parent).mkdir(parents=True)
    shutil.copyfile(source / gemm, tmp / gemm)
    subprocess.run(["git", "apply", PATCH], cwd=tmp, check=True)
    subprocess.run(["c++", "-std=c++17", "-fsyntax-only", "-Itests/test-backend-ops",
                    "-Iggml/include", "-Iggml/src", "-Iinclude", tmp / gemm],
                   cwd=source, check=True)
    gen = tmp / "gen"
    recipes = tmp / "variants.cpp"
    subprocess.run(["c++", "-std=c++17", source / SHADERS / "vulkan-shaders-gen.cpp",
                    "-o", gen], check=True)
    subprocess.run([gen, tmp / "variants.hpp", recipes], check=True)
    changed = []
    count = 0
    for line in recipes.read_text().splitlines():
        if " mul_mmq_cm1.comp " not in line:
            continue
        header, *defines = line.split('"')[1].split(r"\n")
        name, shader, spv16 = header.split()
        if spv16 != "0":
            sys.exit(f"Unexpected SPIR-V version for {name}")
        flags = ["-D" + d for d in defines if d]
        stock, patched = [
            compile_variant(root / SHADERS / shader, flags, tmp / "shader.spv")
            for root in (source, tmp)
        ]
        if (stock != patched) != ("DATA_A_Q6_K=1" in defines):
            sys.exit(f"Unexpected shader difference for {name}")
        if stock != patched:
            changed.append(name)
        count += 1
    if count != 52 or len(changed) != 4:
        sys.exit(f"Unexpected coverage ({len(changed)} changed out of {count})")
    print(f"Validated {count} stock and {count} patched shaders. Changed", *changed)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp))
