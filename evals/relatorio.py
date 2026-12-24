"""Piso mínimo, histórico ao longo do tempo e relatório em JSON e Markdown."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def obter(dados: dict, caminho: str):
    atual = dados
    for parte in caminho.split("."):
        if not isinstance(atual, dict) or parte not in atual:
            return None
        atual = atual[parte]
    return atual


def verificar_limites(relatorio: dict, limites: dict) -> list[str]:
    """Devolve a lista de alertas. Vazia quer dizer que o piso foi respeitado.

    `minimos` e `maximos` usam caminho com ponto dentro das métricas do app.
    Com `estrito_por_caso`, qualquer caso que falhe e não esteja em
    `falhas_conhecidas` também vira alerta: no mock determinístico, a quebra
    de um único caso derruba o eval. `falhas_conhecidas` pode ser lista de IDs
    ou um objeto `{id: motivo}`; no segundo formato, a falha conhecida que
    falhar por outro motivo também vira alerta, para não esconder regressão.
    """

    alertas: list[str] = []
    for app, config in limites.items():
        if app not in relatorio["apps"]:
            continue
        metricas = relatorio["apps"][app]["metricas"]
        for caminho, piso in (config.get("minimos") or {}).items():
            valor = obter(metricas, caminho)
            if valor is None and caminho.startswith("juiz."):
                continue  # juiz só existe com --juiz
            if valor is None or valor < piso:
                alertas.append(f"{app}: {caminho} = {valor} abaixo do piso {piso}")
        for caminho, teto in (config.get("maximos") or {}).items():
            valor = obter(metricas, caminho)
            if valor is None or valor > teto:
                alertas.append(f"{app}: {caminho} = {valor} acima do teto {teto}")
        if config.get("estrito_por_caso"):
            conhecidas = falhas_conhecidas(config)
            for caso in relatorio["apps"][app]["casos"]:
                if caso["acerto"]:
                    continue
                motivos = "; ".join(caso["motivos"])
                if caso["id"] not in conhecidas:
                    alertas.append(f"{app}: caso {caso['id']} falhou ({motivos})")
                elif conhecidas[caso["id"]] and conhecidas[caso["id"]] not in motivos:
                    alertas.append(
                        f"{app}: falha conhecida {caso['id']} mudou de motivo "
                        f"(esperado '{conhecidas[caso['id']]}', veio '{motivos}')"
                    )
    return alertas


def falhas_conhecidas(config: dict) -> dict[str, str | None]:
    """Normaliza `falhas_conhecidas` para `{id: motivo esperado ou None}`."""

    bruto = config.get("falhas_conhecidas") or {}
    if isinstance(bruto, dict):
        return {str(k): (str(v) if v else None) for k, v in bruto.items()}
    return {str(item): None for item in bruto}


def avisos_falhas_conhecidas(relatorio: dict, limites: dict) -> list[str]:
    avisos = []
    for app, config in limites.items():
        if app not in relatorio["apps"]:
            continue
        por_id = {c["id"]: c for c in relatorio["apps"][app]["casos"]}
        for identificador in falhas_conhecidas(config):
            caso = por_id.get(identificador)
            if caso is None:
                avisos.append(f"{app}: {identificador} está em falhas_conhecidas mas não existe nos casos")
            elif caso["acerto"]:
                avisos.append(
                    f"{app}: {identificador} passou e ainda está em falhas_conhecidas; "
                    "tire da lista para travar a melhora"
                )
    return avisos


def linha_historico(relatorio: dict) -> dict:
    linha = {"quando": relatorio["quando"], "modo": relatorio["modo"], "aprovado": relatorio["aprovado"]}
    for app, dados in relatorio["apps"].items():
        m = dados["metricas"]
        linha[app] = {
            "acerto": m.get("acerto"),
            "latencia_ms_p95": obter(m, "observabilidade.latencia_ms_p95"),
            "tokens": (obter(m, "observabilidade.tokens_entrada") or 0)
            + (obter(m, "observabilidade.tokens_saida") or 0),
            "custo_usd": obter(m, "observabilidade.custo_usd"),
        }
        if app == "rag":
            linha[app]["recall_k"] = obter(m, "recuperacao.recall_k")
            linha[app]["taxa_fiel"] = obter(m, "fidelidade.taxa_fiel")
        if app == "agente":
            linha[app]["uso_ferramenta"] = obter(m, "ferramenta.uso_correto")
    return linha


def ultimo_do_historico(caminho: Path, modo: str) -> dict | None:
    if not caminho.exists():
        return None
    ultimo = None
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        try:
            dados = json.loads(linha)
        except json.JSONDecodeError:
            continue
        if dados.get("modo") == modo:
            ultimo = dados
    return ultimo


def agora() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _pct(valor) -> str:
    return "n/a" if valor is None else f"{valor * 100:.1f}%"


def _delta(atual, anterior) -> str:
    if atual is None or anterior is None:
        return ""
    diferenca = (atual - anterior) * 100
    if abs(diferenca) < 0.05:
        return " (=)"
    return f" ({diferenca:+.1f} p.p.)"


def markdown(relatorio: dict, anterior: dict | None) -> str:
    linhas = [
        f"# Relatório de eval ({relatorio['modo']})",
        "",
        f"- Quando: {relatorio['quando']}",
        f"- Resultado: **{'APROVADO' if relatorio['aprovado'] else 'REPROVADO'}**",
        f"- Provedor: {relatorio['provedor']}",
        "",
    ]
    if relatorio["alertas"]:
        linhas += ["## Alertas (abaixo do piso)", ""] + [f"- {a}" for a in relatorio["alertas"]] + [""]
    if relatorio.get("avisos"):
        linhas += ["## Avisos", ""] + [f"- {a}" for a in relatorio["avisos"]] + [""]

    if "rag" in relatorio["apps"]:
        m = relatorio["apps"]["rag"]["metricas"]
        ant = (anterior or {}).get("rag", {})
        r, f, rec, o = m["recuperacao"], m["fidelidade"], m["recusa"], m["observabilidade"]
        linhas += [
            "## rag-vault",
            "",
            "| Métrica | Valor |",
            "| --- | --- |",
            f"| Acerto | {_pct(m['acerto'])}{_delta(m['acerto'], ant.get('acerto'))} |",
            f"| Recusa: precisão / recall | {_pct(rec['precisao'])} / {_pct(rec['recall'])} |",
            f"| Recuperação: fonte no top-k / recall@k | {_pct(r['acerto_fonte_k'])} / {_pct(r['recall_k'])}{_delta(r['recall_k'], ant.get('recall_k'))} |",
            f"| Recuperação: precisão por arquivo / MRR | {_pct(r['precisao_arquivo_k'])} / {r['mrr']} |",
            f"| Fidelidade (casos fiéis) | {_pct(f['taxa_fiel'])} |",
            f"| Respostas com citação válida | {_pct(f['respostas_com_citacao'])} |",
            f"| Citações fora dos trechos | {f['citacoes_invalidas']} |",
            f"| Ancoragem lexical média | {f['ancoragem_lexical_media']} |",
            f"| Latência p50 / p95 (ms) | {o['latencia_ms_p50']} / {o['latencia_ms_p95']} |",
            f"| Tokens entrada / saída{' (estimados)' if o['tokens_estimados'] else ''} | {o['tokens_entrada']} / {o['tokens_saida']} |",
            f"| Custo estimado (USD) / referência {o['modelo_referencia']} | {o['custo_usd']} / {o['custo_referencia_usd']} |",
        ]
        if "juiz" in m:
            linhas.append(f"| Juiz (nota > 3 em todos os critérios) | {_pct(m['juiz']['aprovacao'])} de {m['juiz']['julgados']} |")
        linhas += ["", _tabela_categorias(m["por_categoria"]), ""]
        linhas += _falhas(relatorio["apps"]["rag"]["casos"])

    if "agente" in relatorio["apps"]:
        m = relatorio["apps"]["agente"]["metricas"]
        ant = (anterior or {}).get("agente", {})
        fe, u, o = m["ferramenta"], m["urls"], m["observabilidade"]
        linhas += [
            "## agente-web",
            "",
            "| Métrica | Valor |",
            "| --- | --- |",
            f"| Acerto | {_pct(m['acerto'])}{_delta(m['acerto'], ant.get('acerto'))} |",
            f"| Uso correto da busca | {_pct(fe['uso_correto'])} |",
            f"| Decisão de buscar: precisão / recall | {_pct(fe['decisao_busca']['precisao'])} / {_pct(fe['decisao_busca']['recall'])} |",
            f"| Citou as URLs esperadas | {_pct(u['citou_urls_esperadas'])} |",
            f"| URLs fora da busca | {u['urls_inventadas']} |",
            f"| Chamadas de busca | {fe['chamadas_busca']} |",
            f"| Latência p50 / p95 (ms) | {o['latencia_ms_p50']} / {o['latencia_ms_p95']} |",
            f"| Tokens entrada / saída{' (estimados)' if o['tokens_estimados'] else ''} | {o['tokens_entrada']} / {o['tokens_saida']} |",
            f"| Custo estimado (USD) / referência {o['modelo_referencia']} | {o['custo_usd']} / {o['custo_referencia_usd']} |",
        ]
        if "juiz" in m:
            linhas.append(f"| Juiz (nota > 3 em todos os critérios) | {_pct(m['juiz']['aprovacao'])} de {m['juiz']['julgados']} |")
        linhas += ["", _tabela_categorias(m["por_categoria"]), ""]
        linhas += _falhas(relatorio["apps"]["agente"]["casos"])
    return "\n".join(linhas).rstrip() + "\n"


def _tabela_categorias(categorias: dict) -> str:
    linhas = ["| Categoria | Casos | Acertos | Acerto |", "| --- | --- | --- | --- |"]
    for nome, dados in categorias.items():
        linhas.append(f"| {nome} | {dados['casos']} | {dados['acertos']} | {_pct(dados['acerto'])} |")
    return "\n".join(linhas)


def _falhas(casos: list[dict]) -> list[str]:
    falhas = [c for c in casos if not c["acerto"]]
    if not falhas:
        return ["Todos os casos passaram.", ""]
    linhas = ["Casos que falharam:", ""]
    for caso in falhas:
        linhas.append(f"- `{caso['id']}` ({caso['categoria']}): {'; '.join(caso['motivos']) or 'sem motivo registrado'}")
    return linhas + [""]
