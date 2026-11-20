from dataclasses import dataclass

import pytest

from busca_semantica.mmr import selecionar_mmr


@dataclass
class Item:
    nome: str
    vetor: list[float]


def test_mmr_prefere_diversidade_quando_lambda_e_baixo():
    consulta = [1.0, 0.0]
    itens = [
        Item("igual", [1.0, 0.0]),
        Item("quase", [0.99, 0.141]),
        Item("outro", [0.0, 1.0]),
    ]
    escolhidos = selecionar_mmr(consulta, itens, k=2, lambda_mult=0.3)
    assert [item.nome for item in escolhidos] == ["igual", "outro"]


def test_lambda_um_segue_a_similaridade():
    consulta = [1.0, 0.0]
    itens = [
        Item("igual", [1.0, 0.0]),
        Item("quase", [0.99, 0.141]),
        Item("outro", [0.0, 1.0]),
    ]
    escolhidos = selecionar_mmr(consulta, itens, k=2, lambda_mult=1.0)
    assert [item.nome for item in escolhidos] == ["igual", "quase"]


def test_lambda_invalido():
    with pytest.raises(ValueError):
        selecionar_mmr([1.0], [Item("a", [1.0])], k=1, lambda_mult=1.5)
