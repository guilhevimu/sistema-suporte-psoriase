<img src="docs/capa.svg" width="100%" alt="Psoríase no celular: a rede roda no aparelho, sem servidor. Protótipo de pesquisa, não faz diagnóstico.">

# Sistema de Suporte ao Diagnóstico de Psoríase

Seis redes neurais comparadas para distinguir psoríase de outras condições de pele em fotografias, e um aplicativo Android que executa a escolhida no próprio aparelho, sem enviar a imagem.

Pesquisa de mestrado de Guilherme Vieira Muniz da Silva no Programa de Pós-Graduação em Modelos de Decisão e Saúde da UFPB.

> **Protótipo acadêmico experimental.** Não produz diagnóstico clínico, não confirma nem exclui doença e não recomenda tratamento.

[Dissertação](docs/Dissertacao/) · [Manual do aplicativo](docs/Manual%20APK.pdf) · [Relatório da comparação](resultados_publicos/relatorio_final.html)

## O que se ganha

- **Sem servidor e sem enviar a foto:** a rede roda no próprio aparelho Android.
- **Tempo de escolha:** a comparação mostra qual rede cabe em cada limite de tempo. A MobileNetV2 usa 41% menos tempo por foto que a EfficientNet-B0, com F1 quase igual.
- **Ver a diferença:** na [corrida das redes](https://guilhevimu.github.io/portfolio/psoriase/), cada uma leva o tempo real que levou na pesquisa.

Não há estimativa de ganho clínico: sem validação externa, qualquer número seria invenção.

## Resultado

Média e desvio-padrão de três treinos, em 122 imagens de teste. O tempo é por imagem, em computador, usando só o processador.

| Rede | F1 | Sensibilidade | Especificidade | AUC | Tempo (ms) | Tamanho (MiB) |
|---|---|---|---|---|---|---|
| **EfficientNet-B0** | 0,919 ± 0,023 | 0,932 ± 0,045 | 0,910 ± 0,018 | 0,974 ± 0,010 | 20,95 | 15,58 |
| MobileNetV2 | 0,918 ± 0,018 | 0,949 ± 0,034 | 0,889 ± 0,000 | 0,965 ± 0,016 | 12,28 | 8,72 |
| ShuffleNetV2 x1.0 | 0,913 ± 0,005 | 0,955 ± 0,020 | 0,873 ± 0,016 | 0,977 ± 0,014 | 13,77 | 4,95 |
| DenseNet121 | 0,898 ± 0,024 | 0,898 ± 0,045 | 0,905 ± 0,016 | 0,960 ± 0,017 | 49,59 | 27,10 |
| MobileNetV3 Small | 0,889 ± 0,016 | 0,927 ± 0,020 | 0,852 ± 0,024 | 0,965 ± 0,016 | 7,87 | 5,92 |
| ResNet18 | 0,844 ± 0,027 | 0,876 ± 0,054 | 0,815 ± 0,018 | 0,920 ± 0,002 | 27,02 | 42,71 |

A EfficientNet-B0 foi escolhida pelo F1 médio na validação, antes do teste. A MobileNetV2 chega a um F1 quase igual em 41% menos tempo. Nenhuma diferença passou por teste estatístico.

![Desempenho e tempo das seis redes](resultados_publicos/png/01_desempenho_tempo.png)

## Usar o aplicativo

Requer Android 8.0 ou superior e processador ARM.

1. Instale [`Psoriase_Pesquisa_v0_1_2_.apk`](androidPsoraseApp/Psoriase_Pesquisa_v0_1_2_.apk)
2. Copie [`modelo_android.zip`](androidPsoraseApp/modelo_android.zip) para o aparelho, sem descompactar
3. Importe o ZIP dentro do aplicativo e aguarde o autoteste

O [manual](docs/Manual%20APK.pdf) cobre atualização, medições, exportação em CSV e solução de problemas.

## Repetir o treino

```bash
python Pesquisa/separador.py                          # remove duplicatas e separa treino, validação e teste
python Pesquisa/rinha_modelos_v5.py --base PASTA --verificar
python Pesquisa/rinha_modelos_v5.py --base PASTA
```

`PASTA` contém `Treino`, `Validacao` e `Teste`, cada uma com `PSOR` e `NonPsor`. Em `separador.py`, ajuste antes `BASE_DIR` e `CLASSES`, que apontam para o computador do autor. O treino usa PyTorch, torchvision, NumPy, Pillow, matplotlib e psutil; veja os demais pacotes no início do script.

## O que há aqui

| Pasta | Conteúdo |
|---|---|
| `Pesquisa/` | Separação dos dados, treino, avaliação e explicabilidade |
| `resultados_publicos/` | 18 modelos treinados, gráficos e relatório |
| `androidPsoraseApp/` | Aplicativo e modelo em formato ONNX |
| `docs/` | Dissertação e manual |

## Limites

- **Sem validação externa.** Todas as imagens vêm do mesmo conjunto; falta testar em outra clínica.
- **Origem diferente em cada classe.** O acervo clínico fornece 250 das 386 imagens de psoríase e 44 das 412 das demais. Parte do acerto pode vir do modo de fotografar, não da doença. A dissertação discute isso.
- **Paciente não identificado.** A auditoria remove cópias exatas, mas não garante que fotos do mesmo paciente fiquem no mesmo grupo.
- **Regiões cobertas:** tronco, membros, nádegas e dobras. Cabeça, unhas, pés e regiões íntimas ficaram de fora.
- **Partição não publicada.** O estudo usou 798 imagens e a pasta `Pesquisa/Dataset` tem 972. A lista exata de treino, validação e teste ainda não está no repositório.

## Imagens e licença

As fotografias vêm de fontes com regras próprias: um acervo clínico privado anonimizado, cedido para fins acadêmicos, e as bases PUMCH-ISD, DermIS, DErmPICX e outras. **Não reutilize as imagens sem consultar cada fonte.** O repositório ainda não tem licença definida para código e modelos; fale com o autor antes de reaproveitar.
