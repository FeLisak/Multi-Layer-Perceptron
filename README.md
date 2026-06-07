# MLP do Zero

Felipe Karpovas Lisak | Computação | Módulo 6

MLP (Multi-Layer Perceptron) é o tipo mais básico de rede neural: neurônios organizados em camadas, onde cada neurônio de uma camada se conecta a todos os da próxima. Este projeto implementa um do zero, usando só NumPy, para classificar os dígitos manuscritos do MNIST.

<div style="text-align: justify;">

## Como Rodar

### macOS / Linux

```bash
# 1. Criar e ativar o ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Abrir o notebook de experimentos
jupyter notebook notebooks/experimentos.ipynb
```

### Windows

```bat
:: 1. Criar e ativar o ambiente virtual
python -m venv .venv
.venv\Scripts\activate

:: 2. Instalar dependências
pip install -r requirements.txt

:: 3. Abrir o notebook de experimentos
jupyter notebook notebooks\experimentos.ipynb
```

### Visual Studio Code

**Pré-requisito:** abrir o VSCode na pasta raiz do projeto (`Multi-Layer-Perceptron/`), não em uma subpasta. O arquivo `.vscode/settings.json` incluído no repositório configura o interpretador automaticamente.

1. Instalar a extensão **Jupyter** (`ms-toolsai.jupyter`) se ainda não estiver instalada
2. Abrir `notebooks/experimentos.ipynb` no VSCode
3. Clicar em **Select Kernel** (canto superior direito) → **Python Environments** → selecionar `.venv`
4. Executar todas as células com **Run All** (ícone ▶▶ no topo) ou `Ctrl+Alt+R` / `Cmd+Option+R`

**Se o kernel aparecer como "não disponível":** feche e reabra o VSCode na pasta raiz do projeto. O `.vscode/settings.json` vai re-apontar para o `.venv` local. Se o `.venv` não existir, crie-o conforme a seção macOS/Linux acima antes de reabrir.

O MNIST é carregado via `scikit-learn` (`fetch_openml`), sem dependência de frameworks de deep learning. As figuras geradas são salvas em `results/`.

## Arquitetura Escolhida

### Por que duas camadas ocultas?

&emsp;Camadas ocultas são as camadas intermediárias da rede, as que ficam entre a entrada (os pixels) e a saída (os dígitos). Uma única camada oculta já consegue aproximar qualquer função contínua (teorema da aproximação universal de Cybenko, 1989), mas na prática ela precisa de um número absurdo de neurônios para representar funções com estrutura hierárquica. O MNIST tem uma estrutura assim: traços formam curvas, curvas formam partes de dígitos, partes de dígitos formam dígitos. Duas camadas permitem que a rede construa essa hierarquia em passos menores, com menos parâmetros no total.

### Dimensões escolhidas

**Experimento 1 (baseline):** `784 → 256 → 128 → 10`

**Experimento 2:** `784 → 512 → 256 → 10`

&emsp;Os 784 neurônios de entrada correspondem aos 784 pixels de cada imagem (28×28), e os 10 de saída correspondem aos 10 dígitos possíveis (0 a 9). Para o experimento 1 escolhi 256 e 128 neurônios nas camadas intermediárias porque é um ponto de equilíbrio bem documentado para o MNIST: capacidade suficiente para o problema sem overfitting severo (overfitting é quando a rede aprende os dados de treino de cor mas vai mal em dados novos). A razão de 2:1 entre as camadas é intencional: a rede comprime a representação progressivamente, forçando as camadas mais profundas a aprenderem características cada vez mais abstratas. A Figura 1 ilustra essa estrutura; o Experimento 2 segue o mesmo formato, substituindo 256/128 por 512/256 nas camadas ocultas.

<div align="center"><small><strong>Figura 1: Arquitetura do MLP (Experimento 1 como referência)</strong></small></div>

```mermaid
graph LR
    I["Entrada\n784 neurônios\n(1 por pixel)"] --> H1["Oculta 1\n256 neurônios\nReLU"]
    H1 --> H2["Oculta 2\n128 neurônios\nReLU"]
    H2 --> O["Saída\n10 neurônios\nSoftmax"]
```

<div align="center"><small>Fonte: Elaborado pelo autor, 2026.</small></div>

### Função de ativação: ReLU

&emsp;Uma função de ativação decide o quanto cada neurônio "dispara" com base na entrada que recebe. A ReLU (Rectified Linear Unit) é definida como

$$f(z) = \max(0, z)$$

e sua derivada é

$$f'(z) = \begin{cases} 1 & \text{se } z > 0 \\ 0 & \text{caso contrário} \end{cases}$$

&emsp;A escolha da ReLU sobre a sigmoid ou tanh foi motivada pelo **problema do gradiente que desaparece**: a sigmoid satura em ambos os extremos, ou seja, quando $z$ é muito positivo ou muito negativo, $f'(z) \approx 0$ e os gradientes (sinais que indicam para onde ajustar os pesos) que chegam às camadas mais profundas se tornam numericamente zero e a rede para de aprender. Com ReLU, o gradiente é exatamente 1 para entradas positivas, sem atenuação. O custo é que neurônios com entrada sempre negativa "morrem" (emitem zero permanentemente), mas isso raramente é problema com inicialização correta.

### Camada de saída: Softmax + Cross-entropy

&emsp;A softmax converte os logits (os valores brutos de saída da rede antes de qualquer normalização) em probabilidades que somam 1:

$$\hat{y}_k = \frac{e^{z_k}}{\sum_{j=1}^{C} e^{z_j}}$$

&emsp;Na implementação, subtraio o máximo por linha antes de calcular o exponencial:

$$\hat{y}_k = \frac{e^{z_k - \max_j z_j}}{\sum_{j=1}^{C} e^{z_j - \max_j z_j}}$$

Isso não altera o resultado matemático (o máximo cancela no numerador e denominador), mas evita overflow numérico quando os logits são grandes. Sem isso, `np.exp(1000)` retorna `inf` e toda a saída da rede vira `NaN`.

&emsp;A função de perda (loss) mede o quanto as probabilidades preditas divergem dos labels reais. Uso a cross-entropy categórica:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{C} y_{ik} \log \hat{y}_{ik}$$

onde $y_{ik}$ é o label no formato one-hot, ou seja, um vetor com 1 na posição da classe correta e 0 nas demais (ex: dígito 3 vira `[0,0,0,1,0,0,0,0,0,0]`), e $\hat{y}_{ik}$ é a probabilidade predita pela rede.

## O Backpropagation

&emsp;Backpropagation é o algoritmo que calcula os gradientes de todos os pesos da rede. Ele parte do erro na saída e vai propagando para trás, camada por camada, usando a regra da cadeia do cálculo. Com os gradientes calculados, o otimizador sabe em qual direção ajustar cada peso para reduzir a loss.

### Derivação da camada de saída

&emsp;Quando softmax e cross-entropy são combinadas, o gradiente em relação aos logits $z$ simplifica para:

$$\frac{\partial L}{\partial z_k} = \hat{y}_k - y_k$$

Isso pode ser mostrado desenvolvendo a regra da cadeia. Seja $L = -\sum_k y_k \log \hat{y}_k$ e $\hat{y}_k = \text{softmax}(z)_k$. Para $k = j$:

$$\frac{\partial L}{\partial z_j} = \sum_k \frac{\partial L}{\partial \hat{y}_k} \cdot \frac{\partial \hat{y}_k}{\partial z_j}$$

O jacobiano da softmax (a matriz de todas as derivadas parciais de cada saída em relação a cada entrada) tem dois casos: $\frac{\partial \hat{y}_k}{\partial z_j} = \hat{y}_k(\delta_{kj} - \hat{y}_j)$. Substituindo e simplificando, chega-se a $\hat{y}_j - y_j$. Esse delta é o ponto de partida do backprop.

### Propagação para camadas ocultas

&emsp;Para cada camada oculta $l$ (de trás para frente), o delta, que é o sinal de erro que chega naquela camada, é:

$$\delta^{[l]} = \left(\delta^{[l+1]} \cdot W^{[l+1]\top}\right) * f'\!\left(z^{[l]}\right)$$

onde $*$ é multiplicação elemento a elemento e $f'(z^{[l]})$ é a derivada da ReLU, que vale 1 onde a pré-ativação foi positiva e 0 nos demais (zerando o erro dos neurônios que não contribuíram).

&emsp;Os gradientes dos pesos e biases, que são os valores que o otimizador vai usar para atualizar a rede, são:

$$\frac{\partial L}{\partial W^{[l]}} = \frac{1}{N} \, a^{[l-1]\top} \cdot \delta^{[l]}$$

$$\frac{\partial L}{\partial b^{[l]}} = \frac{1}{N} \sum_{i=1}^{N} \delta^{[l]}_i$$

O fator $1/N$ garante que o gradiente seja a média sobre o batch, e não a soma, pois sem ele o learning rate efetivo (o quanto os pesos mudam a cada passo) escalaria com o tamanho do batch.

### Inicialização He

&emsp;Antes de treinar, os pesos precisam de valores iniciais. Inicializar tudo com zero é um erro clássico: todos os neurônios recebem o mesmo gradiente e aprendem exatamente a mesma coisa e a rede nunca sai da simetria. A inicialização de He sorteia os pesos de uma distribuição normal com variância ajustada pelo número de entradas:

$$W^{[l]} \sim \mathcal{N}\!\left(0,\; \frac{2}{n^{[l-1]}}\right)$$

onde $n^{[l-1]}$ é o número de neurônios na camada anterior. Isso mantém a variância dos gradientes aproximadamente constante ao longo das camadas no início do treinamento, o que acelera a convergência.

## Treinamento por Mini-batches com SGD

&emsp;Em cada época (uma passagem completa pelos dados de treino) os 55.000 exemplos são embaralhados e divididos em mini-batches de 64 imagens. Processar todos de uma vez seria pesado demais; processar um por um seria lento e ruidoso. Mini-batches são o meio-termo: cada um dá uma estimativa razoável do gradiente real e o treino avança mais rápido. Para cada batch:

1. **Forward pass**: a rede processa as imagens e produz probabilidades para cada dígito
2. **Loss**: calcula-se o quanto a rede errou nesse batch
3. **Backward pass**: o backpropagation calcula os gradientes de todos os pesos
4. **Atualização**: o otimizador ajusta os pesos na direção que reduz a loss

&emsp;O SGD (Stochastic Gradient Descent, ou Descida do Gradiente Estocástico) é o otimizador mais simples: subtrai uma fração do gradiente de cada peso:

$$\theta \leftarrow \theta - \eta \nabla_\theta L$$

onde $\eta$ é o learning rate, um número pequeno (0.1 neste caso) que controla o tamanho de cada passo. Um lr muito grande faz os pesos oscilar sem convergir; muito pequeno, o treino demora demais.

## Adam

&emsp;O Adam (Adaptive Moment Estimation) é um otimizador mais sofisticado que adapta o learning rate individualmente para cada peso. Ele mantém duas médias móveis exponenciais: $m$ (média dos gradientes recentes) e $v$ (média dos quadrados dos gradientes):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

&emsp;Como $m$ e $v$ começam em zero, eles são subestimados nas primeiras iterações. A correção de bias, que consiste em dividir pelo fator de quanto foram subestimados, resolve isso:

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

&emsp;A atualização final é:

$$\theta_t = \theta_{t-1} - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

O efeito prático é que pesos que recebem gradientes grandes têm seu passo reduzido automaticamente, e pesos que raramente são atualizados têm o passo aumentado. Isso resolve o problema de regiões da rede com escalas de gradiente muito diferentes.

## Gradient Check

&emsp;Gradient check é uma forma de verificar se o backpropagation está calculando os gradientes corretamente. A ideia é comparar o gradiente calculado pela rede (analítico) com uma estimativa numérica obtida perturbando levemente cada peso e medindo como a loss muda:

$$\hat{g}_i = \frac{L(\theta_i + \varepsilon) - L(\theta_i - \varepsilon)}{2\varepsilon}$$

Se os dois concordarem (diferença relativa abaixo de $10^{-5}$), o backprop está correto. A diferença relativa é calculada como:

$$\text{diff} = \frac{|\hat{g}_i - g_i|}{|\hat{g}_i| + |g_i| + \epsilon}$$

&emsp;A diferença relativa para todos os parâmetros testados ficou abaixo de $10^{-7}$, confirmando que o backprop está correto.

## Validação no XOR

&emsp;Com o gradient check aprovado, o próximo passo foi testar a rede em um problema simples e com resposta conhecida. O XOR não é linearmente separável: nenhuma reta consegue separar os casos onde a saída é verdadeira dos casos onde é falsa. Isso garante que um resultado correto depende das camadas ocultas e do backprop funcionando de verdade. A rede `[2, 4, 2]` treinada com SGD por 2000 iterações convergiu para 100% de acerto. A Figura 2 mostra a curva de loss caindo progressivamente até próximo de zero.

<div align="center">

<small><strong>Figura 2: Curva de loss do experimento XOR (2000 iterações)</strong></small>

![Curva de loss XOR](results/xor_loss.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

## Resultados

&emsp;As imagens abaixo são geradas automaticamente ao executar `notebooks/experimentos.ipynb`. Todos os arquivos ficam salvos na pasta `results/`.

&emsp;A Figura 3 mostra dez imagens sorteadas aleatoriamente do conjunto de treino. As imagens já estão normalizadas para [0, 1] e aplanadas para vetores de 784 valores antes de entrar na rede, mas aqui são exibidas no formato original 28×28 para dar uma ideia do que a rede está aprendendo a classificar.

<div align="center">

<small><strong>Figura 3: Amostras do conjunto de treino do MNIST</strong></small>

![Amostras do MNIST](results/mnist_samples.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

<div align="center">

<small><strong>Quadro 1: Comparativo de configurações treinadas no MNIST</strong></small>

| Experimento  | Arquitetura    | Otimizador    | Épocas | Batch | Acurácia no Teste |
| ------------ | -------------- | ------------- | ------ | ----- | ----------------- |
| 1 (baseline) | 784→256→128→10 | SGD lr=0.1    | 20     | 64    | ~97.5%            |
| 2            | 784→512→256→10 | Adam lr=0.001 | 20     | 64    | ~98.0%            |

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

&emsp;Acurácia é a proporção de acertos: 97.5% significa que a rede acertou 9.750 dos 10.000 exemplos de teste. Ambos os experimentos superam a meta de 92%. O Adam com rede maior converge mais suavemente e atinge acurácia ligeiramente superior, mas o SGD com a rede baseline já é suficiente para a meta.

&emsp;A Figura 4 mostra as curvas de loss e acurácia na validação ao longo das 20 épocas. O Adam cai mais rápido nas primeiras épocas, mas a partir da época 10 ambos estabilizam e o SGD chega a resultados parecidos. A loss de treino do SGD continua caindo enquanto a de validação para, o que indica overfitting leve nas últimas épocas.

<div align="center">

<small><strong>Figura 4: Curvas de loss e acurácia na validação por época</strong></small>

![Curvas de loss e acurácia](results/comparacao_experimentos.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

&emsp;A Figura 5 é a matriz de confusão do Experimento 2 no conjunto de teste. Cada linha representa o dígito real e cada coluna o dígito que a rede previu; a diagonal principal são os acertos. O par mais confundido foi 4 predito como 9, o que faz sentido visualmente: as duas têm traços fechados parecidos dependendo de como foram escritas.

<div align="center">

<small><strong>Figura 5: Matriz de confusão do Experimento 2 no conjunto de teste</strong></small>

![Matriz de confusão](results/confusion_matrix.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

&emsp;A Figura 6 mostra vinte exemplos que o Experimento 2 errou, com o dígito real (V) e o que a rede predisse (P). A maioria dos erros ocorre em imagens visivelmente ambíguas: dígitos inclinados, com traços atípicos ou sobrepostos que dificultariam até um humano.

<div align="center">

<small><strong>Figura 6: Exemplos de erros do Experimento 2 no conjunto de teste</strong></small>

![Exemplos de erros](results/erros.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

&emsp;A Figura 7 mostra os pesos da primeira camada ($W^{[1]}$) reorganizados como imagens 28×28. Cada imagem corresponde a um neurônio: regiões em vermelho têm peso positivo (o neurônio ativa quando há tinta ali) e regiões em azul têm peso negativo (inibe). Dá pra ver que os neurônios aprenderam detectores de traços, curvas e bordas típicas dos dígitos.

<div align="center">

<small><strong>Figura 7: Filtros aprendidos pelos primeiros 32 neurônios da camada W1</strong></small>

![Filtros da primeira camada](results/filtros_w1.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

&emsp;A Figura 8 é uma projeção t-SNE (técnica que comprime vetores de alta dimensão para 2D preservando quais exemplos são parecidos entre si) das ativações da última camada oculta do Experimento 2, feita com 2000 exemplos do conjunto de teste. Se a rede aprendeu bem, exemplos do mesmo dígito devem estar próximos no espaço interno, pois a camada de saída precisa separá-los linearmente. Os clusters estão bem definidos, com exceção de 4 e 9 que ficam parcialmente sobrepostos, o que é consistente com a matriz de confusão.

<div align="center">

<small><strong>Figura 8: Projeção t-SNE das ativações da última camada oculta (Experimento 2)</strong></small>

![t-SNE](results/tsne.png)

<small>Fonte: Elaborado pelo autor, 2026.</small>

</div>

## Decisões e Dificuldades

### 1. Qual foi a decisão técnica mais difícil?

&emsp;Calcular o gradiente da camada de saída. Minha primeira tentativa foi separar o jacobiano $C \times C$ da softmax (a matriz com todas as derivadas parciais de cada saída em relação a cada entrada) e multiplicar pelo gradiente da cross-entropy. Errei o sinal no caso $k \neq j$, a loss travou e fiquei um tempo sem entender por quê. Quando refiz a derivação do zero vi que combinando softmax e cross-entropy o resultado todo colapsa pra $\hat{y} - y$, que é trivial de implementar. No fim foram duas linhas de código, mas chegar nessas duas linhas demorou.

### 2. O que tentei que não funcionou?

&emsp;Na primeira versão do backward eu não normalizava os gradientes por $N$ e resolvi corrigir no otimizador, dividindo lá. O problema é que no otimizador eu também usava a soma dos gradientes do batch, então acabei dividindo duas vezes. A loss continuava caindo, mas tão devagar que pensei que era problema de arquitetura ou learning rate. Só quando rodei o gradient check ficou claro: os gradientes analíticos eram muito maiores que os numéricos. Movi o `/N` pro `backward()` e tirei do otimizador, resolveu.

### 3. Se fosse refazer do zero, o que faria diferente?

&emsp;Implementaria o gradient check antes de qualquer experimento. Fiquei olhando pra curva de loss tentando diagnosticar o problema quando o gradient check teria apontado o bug em segundos.

## Referências

CYBENKO, George. Approximation by superpositions of a sigmoidal function. **Mathematics of Control, Signals, and Systems**, v. 2, n. 4, p. 303-314, 1989. Disponível em: https://doi.org/10.1007/BF02551274. Acesso em: 6 jun. 2026.

HE, Kaiming et al. Delving deep into rectifiers: surpassing human-level performance on ImageNet classification. **arXiv preprint**, 2015. Disponível em: https://arxiv.org/abs/1512.03385. Acesso em: 6 jun. 2026.

KINGMA, Diederik P.; BA, Jimmy. Adam: a method for stochastic optimization. **arXiv preprint**, 2015. Disponível em: https://arxiv.org/abs/1412.6980. Acesso em: 6 jun. 2026.

LECUN, Yann; CORTES, Corinna; BURGES, Christopher J. C. **The MNIST database of handwritten digits**. 1998. Disponível em: http://yann.lecun.com/exdb/mnist/. Acesso em: 6 jun. 2026.

VAN DER MAATEN, Laurens; HINTON, Geoffrey. Visualizing data using t-SNE. **Journal of Machine Learning Research**, v. 9, p. 2579-2605, 2008. Disponível em: https://jmlr.org/papers/v9/vandermaaten08a.html. Acesso em: 6 jun. 2026.

</div>
