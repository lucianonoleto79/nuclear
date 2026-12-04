"""Pasta padronizada de cada caso (mesma ideia do ``CaseDir`` do fvm-cfd).

Cada simulação grava em ``results/<caso>/``::

    01_dominio.png               domínio e condições de contorno
    02_malha.png                 malha (completa e detalhe)
    02b_qualidade_malha.png      métricas da malha do gerador mesh2d (OQ, dissimetria)
    02c_qualidade_geometria.png  métricas das cut-cells (só casos com parede curva)
    malha.json                   estatísticas e métricas da malha
    03_convergencia.png          curva de convergência
    03_residuos.csv              resíduos de todas as iterações
    04_resultados.png            resultados
    resultados.json              números do caso
    simulacao.log                log completo (tudo o que aparece no console)
    checkpoint.pkl               estado para retomar a simulação (apagado ao terminar)
    PARAR                        crie este arquivo para pausar: o caso grava o checkpoint
                                 no fim do bloco atual e sai (retome com --resume)
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import pickle
import shutil
import sys
import time

import numpy as np


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def utf8_console() -> None:
    """Console em UTF-8 (no Windows o padrão cp1252 estraga acentos e símbolos)."""
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


class CaseDir:
    FILES = {
        "dominio": "01_dominio.png",
        "malha": "02_malha.png",
        "qualidade": "02b_qualidade_malha.png",
        "geometria": "02c_qualidade_geometria.png",
        "malha_json": "malha.json",
        "convergencia": "03_convergencia.png",
        "residuos": "03_residuos.csv",
        "resultado": "04_resultados.png",
        "json": "resultados.json",
        "log": "simulacao.log",
        "estado": "estado.npz",
        "checkpoint": "checkpoint.pkl",
        "parar": "PARAR",
    }

    def __init__(self, root, name: str):
        self.name = name
        self.path = pathlib.Path(root) / name
        self.path.mkdir(parents=True, exist_ok=True)

    def __getattr__(self, key):
        if key in CaseDir.FILES:
            return self.path / CaseDir.FILES[key]
        raise AttributeError(key)

    @contextlib.contextmanager
    def logging(self, mode: str = "w"):
        """Copia tudo o que sai no console para ``simulacao.log``."""
        f = open(self.log, mode, encoding="utf-8", buffering=1)  # por linha: o log cresce durante a simulação
        old = sys.stdout
        sys.stdout = _Tee(old, f)
        try:
            yield f
        finally:
            sys.stdout = old
            f.close()

    # ------------------------------------------------------------ pausa e retomada
    def write_checkpoint(self, data: dict) -> None:
        """Grava o checkpoint de forma atômica (um desligamento no meio não corrompe o anterior)."""
        tmp = self.checkpoint.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(data | {"gravado_em": time.strftime("%Y-%m-%d %H:%M:%S")}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.checkpoint)

    def read_checkpoint(self) -> dict:
        with open(self.checkpoint, "rb") as f:
            return pickle.load(f)

    def stop_requested(self) -> bool:
        return self.parar.exists()

    def finish_run(self) -> None:
        """Simulação concluída: remove o checkpoint e um eventual pedido de pausa."""
        for f in (self.checkpoint, self.parar):
            f.unlink(missing_ok=True)

    def save_json(self, data) -> None:
        self.json.write_text(json.dumps(_plain(data), indent=2, ensure_ascii=False), encoding="utf-8")

    def copy_mesh_from(self, other: "CaseDir") -> None:
        """Reaproveita as figuras de domínio/malha de outro caso com a mesma malha."""
        for k in ("malha", "qualidade", "geometria", "malha_json"):
            src = getattr(other, k)
            if src.exists() and src != getattr(self, k):
                shutil.copy(src, getattr(self, k))

    def announce(self) -> None:
        print(f"Arquivos do caso em {self.path}:")
        for k, f in CaseDir.FILES.items():
            p = self.path / f
            if p.exists():
                print(f"  {f}")


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


class SimulationPaused(Exception):
    """Pausa pedida (arquivo PARAR): o checkpoint já foi gravado."""


def banner(text: str) -> None:
    print("=" * 72)
    print(text)
    print("=" * 72)
