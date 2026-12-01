import textwrap
from pathlib import Path

import pytest

import firing_pin_launch as fl

pytest.importorskip("yaml")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def specs(yaml_text):
    return fl.parse_k8s_manifest(textwrap.dedent(yaml_text))


def ids(spec, severity=None):
    return sorted(v.rule_id for v in fl.check_launch(spec).violations
                  if severity is None or v.severity == severity)


def test_good_indexed_job():
    (spec,) = fl.load_specs(EXAMPLES / "indexed_job_good.yaml")
    assert (spec.name, spec.nodes, spec.gpus_per_node) == ("Job/llama-ft", 2, 2)
    assert spec.launchers[0].opts["node_rank"] == fl.PER_PROCESS
    assert ids(spec) == []


def test_broken_job():
    (spec,) = fl.load_specs(EXAMPLES / "indexed_job_broken.yaml")
    assert ids(spec, "ERROR") == ["FPK001", "FPL001", "FPL002", "FPL005", "FPL006"]


JOB = """\
    apiVersion: batch/v1
    kind: Job
    metadata: {name: ft}
    spec:
      completionMode: Indexed
      completions: 2
      parallelism: 2
      template:
        spec:
          %s
          containers:
            - name: t
              command: [torchrun, --nnodes=2, --nproc_per_node=1, --rdzv_backend=c10d,
                        "--rdzv_endpoint=ft-0.ft:29500", train.py]
              resources: {limits: {nvidia.com/gpu: 1}}
    """


def test_indexed_job_without_subdomain():
    (spec,) = specs(JOB % "restartPolicy: Never")
    assert ids(spec) == ["FPK002"]


def test_service_not_headless():
    text = textwrap.dedent(JOB % "subdomain: ft") + "---\napiVersion: v1\nkind: Service\nmetadata: {name: ft}\nspec: {}\n"
    (spec,) = specs(text)
    assert ids(spec, "ERROR") == ["FPK002"]


def test_service_defined_elsewhere_is_a_warning():
    (spec,) = specs(JOB % "subdomain: ft")
    assert ids(spec, "WARNING") == ["FPK002"]


def test_k8s_expands_dollar_paren_from_env():
    (spec,) = specs("""\
        apiVersion: batch/v1
        kind: Job
        metadata: {name: ft}
        spec:
          template:
            spec:
              containers:
                - name: t
                  env: [{name: GPUS, value: "4"}]
                  command: [torchrun, "--nproc_per_node=$(GPUS)", train.py]
                  resources: {limits: {nvidia.com/gpu: 4}}
        """)
    assert spec.launchers[0].opts["nproc_per_node"] == "4"
    assert ids(spec) == []


PYTORCHJOB = """\
    apiVersion: kubeflow.org/v1
    kind: PyTorchJob
    metadata: {name: ft}
    spec:
      nprocPerNode: "4"
      pytorchReplicaSpecs:
        Master:
          replicas: 1
          template:
            spec:
              containers:
                - name: pytorch
                  command: [torchrun, train.py]
                  resources: {limits: {nvidia.com/gpu: 4}}
        Worker:
          replicas: 3
          template:
            spec:
              containers:
                - name: pytorch
                  command: [torchrun, train.py]
                  resources: {limits: {nvidia.com/gpu: %d}}
    """


def test_pytorchjob_operator_supplies_rendezvous():
    (spec,) = specs(PYTORCHJOB % 4)
    assert (spec.name, spec.nodes) == ("PyTorchJob/ft", 4)
    assert ids(spec) == []


def test_pytorchjob_mismatched_gpus():
    (spec,) = specs(PYTORCHJOB % 2)
    assert "FPK003" in ids(spec, "ERROR")


def test_multi_doc_and_unrelated_kinds():
    text = textwrap.dedent(JOB % "subdomain: ft") + "---\napiVersion: v1\nkind: ConfigMap\nmetadata: {name: c}\n"
    assert [s.name for s in specs(text)] == ["Job/ft"]
