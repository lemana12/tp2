###############################################################################
# Snakefile
# TP2 - Grand Projet Intégrateur Doctoral
###############################################################################

PYTHON = "uv run python"

rule all:
    input:
        "outputs/models/pinn_model.pth",
        "outputs/figures/heatmap_solution.pdf",
        "outputs/figures/prediction_error.pdf",
        "outputs/reports/pinn_surface.html"


###############################################################################
# MODULE 3
###############################################################################

rule derive_symbolic:
    output:
        "outputs/symbolic_complete.txt"
    shell:
        r"""
        {PYTHON} src/symbolic_derivation.py
        python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True); Path(r'{output}').write_text('Module 3 terminé')"
        """


###############################################################################
# MODULE 4
###############################################################################

rule ingest_and_vectorize:
    input:
        "outputs/symbolic_results.json"
    output:
        "outputs/grid_data.npz"
    shell:
        """
        uv run python src/numerical_core.py
        """

###############################################################################
# MODULE 5
###############################################################################

rule analyze_stability:
    input:
        "outputs/grid_data.npz"
    output:
        "outputs/stability_report.json"
    shell:
        r"""
        {PYTHON} src/stability.py
        """


###############################################################################
# MODULE 6
###############################################################################

rule hpc_acceleration:
    input:
        "outputs/stability_report.json"
    output:
        "outputs/hpc_benchmark.json"
    shell:
        r"""
        {PYTHON} src/hpc_acceleration.py
        """
       


###############################################################################
# MODULE 7
###############################################################################

rule train_pinn:
    input:
        "outputs/hpc_benchmark.json"
    output:
        "outputs/models/pinn_model.pth"
    shell:
        r"""
        {PYTHON} src/deep_pinn.py
        """


###############################################################################
# MODULE 8
###############################################################################

rule generate_plots:
    input:
        "outputs/models/pinn_model.pth"
    output:
        "outputs/figures/heatmap_solution.pdf",
        "outputs/figures/prediction_error.pdf",
        "outputs/reports/pinn_surface.html"
    shell:
        r"""
        {PYTHON} src/visualization.py
        """


###############################################################################
# UTILITAIRES
###############################################################################

rule lint:
    shell:
        """
        uv run ruff check src tests
        uv run mypy --strict src
        """


rule test:
    shell:
        """
        uv run pytest tests --cov=src
        """


rule clean:
    shell:
        r"""
        python -c "import shutil, pathlib; p=pathlib.Path('outputs'); shutil.rmtree(p, ignore_errors=True)"
        """