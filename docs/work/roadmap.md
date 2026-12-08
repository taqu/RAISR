RAISR（Rapid and Accurate Image Super-Resolution）は、リアルタイムレンダリング向けの軽量なアップスケーラーとして面白い選択肢です。

CNNベースの超解像とは異なり、事前学習した線形フィルターを画像の局所的な特徴に応じて選択する方式なので、HLSL Compute Shaderで比較的効率よく実装できます。Tensor Coreなどの専用ハードウェアにも依存しません。

今回の実装では、論文の再現そのものよりも、**RAISRの原理を維持しながら、リアルタイムGPU処理に最適化すること**を目標にするのがよいと思います。

## **1. RAISRの基本アーキテクチャ**

学習処理はPythonでオフライン実行し、推論処理はHLSLのみで完結させます。実行時に必要なのは、画像、学習済みフィルターテーブル、少量のパラメータだけです。

## **2. オリジナルRAISRとGPU最適化版の比較**

[RAISR: Rapid and Accurate Image Super Resolution](https://arxiv.org/abs/1606.01299?utm_source=chatgpt.com) では、11×11のフィルターと、9×9の勾配解析領域を使用しています。2倍アップスケーリングの場合、角度・強度・コヒーレンス・ピクセル位相の組み合わせで864個のフィルターを使用します。

[image](https://www.google.com/s2/favicons?domain=https://www.academia.edu\&sz=32)

Academia+1



これをそのままGPUに実装する必要はありません。

| パラメータ            | Original | GPU最適化案  |
| ---------------- | -------- | -------- |
| Angle bins       | 24       | 8～16     |
| Strength bins    | 3        | 2～3      |
| Coherence bins   | 3        | 2～3      |
| Pixel types      | 4        | 4        |
| Filter size      | 11×11 HR | 5×5 LR   |
| Gradient window  | 9×9 HR   | 3×3 LR   |
| Filter precision | FP32基準   | FP16     |
| Accumulation     | FP32     | FP32     |
| Filtering        | HR空間     | LR空間     |
| Upsampling       | 事前補間     | フィルターに統合 |
| Dispatch         | 複数処理     | 1～2回を目標  |

特に重要なのは、フィルターのサイズを単純に小さくするのではなく、**高解像度空間でのフィルタリングを低解像度空間でのフィルタリングに置き換えること**です。

## **3. Polyphase Filterによる最適化**

2倍のアップスケーリングでは、LRの1ピクセルに対して、HRの4ピクセルが対応します。

同じ25個の入力サンプルを再利用して、位相の異なる4個の出力を生成する。

Bilinear Upsamplingは線形演算なので、後段の線形フィルターと統合できます。この最適化の可能性はオリジナルの論文でも言及されています。

[image](https://www.google.com/s2/favicons?domain=https://www.academia.edu\&sz=32)

Academia



今回はさらに踏み込んで、LR画像からHR画像を直接復元するフィルターを学習します。

\\[ H(2x+i,2y+j)= \sum\_{u=-r}^{r}\sum\_{v=-r}^{r} L(x+u,y+v)W\_{k,p}(u,v) \\]

- \\(k\\)：局所的な画像特徴から算出したHash
- \\(p\\)：出力ピクセルの位相（0～3）
- \\(r\\)：フィルター半径
- \\(W\\)：学習済みフィルター係数

LRの1ピクセルを1スレッドに割り当て、4ピクセルを同時に生成します。

これによって、勾配解析、Hash計算、入力画像のロードを4出力間で共有できます。

## **4. フィルターサイズと個数の最適化**

最初から1種類に決め打ちせず、複数の構成を学習して比較するべきです。

| Profile    | Angle | Strength | Coherence | Filters | Kernel |
| ---------- | ----- | -------- | --------- | ------- | ------ |
| Ultra Fast | 8     | 2        | 2         | 128     | 3×3    |
| Fast       | 8     | 3        | 2         | 192     | 5×5    |
| Balanced   | 12    | 3        | 2         | 288     | 5×5    |
| Quality    | 16    | 3        | 3         | 576     | 7×7    |
| Original   | 24    | 3        | 3         | 864     | 11×11  |

### **フィルターテーブルの容量**

FP16で格納した場合の、パディングを含まない理論容量です。

Ultra Fast

2.25 KiB

Fast

9.38 KiB

Balanced

14.06 KiB

Quality

55.13 KiB

Original

204.19 KiB

### **4K出力時のフィルタリング演算量**

輝度チャンネルのみ、Hash計算や色復元を除外した理論値です。

3×3

74.6 M MAC

5×5

207.4 M MAC

7×7

406.4 M MAC

9×9

671.8 M MAC

11×11

1003.6 M MAC

5×5の場合、11×11と比較してフィルタリングの積和演算を約79%削減できます。

ただし、LR空間とHR空間ではフィルターの実質的な作用範囲が異なるので、タップ数だけで画質を比較することはできません。

### **インタラクティブな構成検討**

Filter size5×5

Angle bins12

Strength bins

1234

Coherence bins

1234

Weight precision

FP16FP32

Output resolution4K

Filter count

# **288**

Filter table size

# **14.06 KiB**

MAC / frame

# **207.36 M**

60 FPS filtering cost

# **24.88 GFLOPS**

2×アップスケーリング、輝度のみ、1 MAC = 2 FLOPsとして計算。メモリアクセスやHash計算のコストは含まない。

## **5. Structure Tensorの最適化**

RAISRでは局所的な勾配からStructure Tensorを構築します。

\\[ J= \begin{pmatrix} A&B\\\ B&C \end{pmatrix} \\]

\\[ A=\sum w_i g\_{x,i}^2,\quad B=\sum w_i g\_{x,i}g\_{y,i},\quad C=\sum w_i g\_{y,i}^2 \\]

2×2の対称行列なので、汎用的な固有値分解は必要ありません。

\\[ D=\sqrt{(A-C)^2+4B^2} \\]

\\[ \lambda_1=\frac{A+C+D}{2} \\]

\\[ \lambda_2=\frac{A+C-D}{2} \\]

勾配方向は、

\\[ \theta=\frac{1}{2}\operatorname{atan2}(2B,A-C) \\]

で求められます。

### **HLSL実装**

GPU最適化版では、StrengthとCoherenceの定義も簡略化できます。

```
#define ANGLE_BINS      12
#define STRENGTH_BINS    3
#define COHERENCE_BINS   2

static const float INV_PI = 0.31830988618f;

uint ComputeHash(float3 tensor)
{
    float A = tensor.x;
    float B = tensor.y;
    float C = tensor.z;

    float trace = A + C;
    float diff  = A - C;

    float D = sqrt(max(
        diff * diff + 4.0f * B * B, 0.0f));

    float strength = 0.5f * (trace + D);
    float coherence = saturate(
        D / max(trace, 1e-8f));

    float angle = 0.0f;

    if (D > 1e-8f)
    {
        angle = 0.5f * atan2(2.0f * B, diff);
        angle = frac(angle * INV_PI);
    }

    uint angleBin = min(
        (uint)(angle * ANGLE_BINS),
        ANGLE_BINS - 1);

    // Initial thresholds; calibrate during training.
    uint strengthBin =
        (strength >= 0.0004f ? 1u : 0u) +
        (strength >= 0.0040f ? 1u : 0u);

    uint coherenceBin =
        coherence >= 0.5f ? 1u : 0u;

    return
        (angleBin * STRENGTH_BINS + strengthBin)
        * COHERENCE_BINS + coherenceBin;
}
```

ここではCoherenceを以下の式に変更しています。

\\[ \mu'=\frac{\lambda_1-\lambda_2} {\lambda_1+\lambda_2} \\]

オリジナルRAISRの平方根を使う定義とは異なりますが、固有値の比に対して単調な関係にあるため、閾値を調整して再学習することで利用できます。

さらに最適化する場合は、`atan2()`も除去できます。倍角空間での方向ベクトル `(A-C, 2B)` を利用して、事前計算した角度境界との比較でBinを決定する方式です。

ただし、まずは`atan2()`版を基準にして、GPUプロファイリングの結果から判断するべきです。

## **6. Compute Shaderの設計**

### **1スレッドで4ピクセルを処理する**

フィルター係数も4位相分をまとめて格納します。

```
struct FilterTap
{
    float4 weights;
};
```

実際にはFP16を利用して、1タップ当たり8バイトにします。

```
// Each uint contains two FP16 values.
// x: Phase 0, Phase 1
// y: Phase 2, Phase 3

StructuredBuffer<uint2> FilterWeights : register(t1);

float4 LoadFilterWeights(uint index)
{
    uint2 packed = FilterWeights[index];

    return float4(
        f16tof32(packed.x & 0xffffu),
        f16tof32(packed.x >> 16),
        f16tof32(packed.y & 0xffffu),
        f16tof32(packed.y >> 16)
    );
}
```

フィルターのメモリレイアウトは以下のようになります。

```
// CPU-side logical layout
weights[hash][tap][phase];
```

これによって1回の係数ロードと1回の入力サンプルロードで、4ピクセル分の積和演算が可能になります。

### **5×5フィルタリングの実装**

```
#define FILTER_SIZE   5
#define FILTER_RADIUS 2
#define FILTER_TAPS   25

#define GROUP_SIZE    8
#define TILE_SIZE     12

groupshared float SharedLuma[TILE_SIZE][TILE_SIZE];

float4 ApplyFilter(uint hash, uint2 localID)
{
    float4 result = 0.0f;

    uint filterBase = hash * FILTER_TAPS;

    [unroll]
    for (uint y = 0; y < FILTER_SIZE; ++y)
    {
        [unroll]
        for (uint x = 0; x < FILTER_SIZE; ++x)
        {
            uint tap = y * FILTER_SIZE + x;

            float value =
                SharedLuma[localID.y + y]
                          [localID.x + x];

            float4 weights =
                LoadFilterWeights(filterBase + tap);

            result = mad(value, weights, result);
        }
    }

    return result;
}
```

`float4`の使用は入力サンプルとアドレス計算を共有するためのものです。GPUで必ず1命令のベクトル演算になるわけではありません。

## **7. Groupshared Memoryによる最適化**

5×5フィルターを8×8スレッドで処理する場合、必要な入力タイルは12×12になります。

| Thread group | Tile size | Texture loads / LR pixel | LDS容量   |
| ------------ | --------- | ------------------------ | ------- |
| 8×8          | 12×12     | 2.25                     | 576 B   |
| 16×8         | 20×12     | 1.875                    | 960 B   |
| 16×16        | 20×20     | 1.5625                   | 1,600 B |

勾配計算を3×3の範囲で行い、中央差分を使用する場合も半径2の入力領域で収まります。

つまり、フィルタリングとStructure Tensor計算で同じShared Memoryを利用できます。

Texture Cacheの性能次第ではGroupshared Memoryを使わない方が速い可能性もあるため、両方の実装を用意して比較します。

## **8. フィルター個数のさらなる削減**

角度の対称性を利用すると、フィルター数をさらに減らせます。

反転とXY交換によって勾配方向を0～45°の範囲に正規化する。

RAISRの改良研究である[Improved image denoising via RAISR with fewer filters](https://link.springer.com/article/10.1007/s41095-021-0213-0?utm_source=chatgpt.com)でも、幾何学的な対称性を利用したフィルター数削減が提案されています。

[image](https://www.google.com/s2/favicons?domain=https://link.springer.com\&sz=32)

Springer+1



例えばBalanced構成なら、

| 項目             | 通常        | 対称性利用    |
| -------------- | --------- | -------- |
| Angle bins     | 12        | 3        |
| Strength bins  | 3         | 3        |
| Coherence bins | 2         | 2        |
| Pixel types    | 4         | 4        |
| Filters        | 288       | 72       |
| FP16容量         | 14.06 KiB | 3.52 KiB |

ただし、LRパッチを反転・転置する際には、出力の4位相も対応するように入れ替える必要があります。

また、フィルター数の削減はメモリ容量とキャッシュ効率には有効ですが、MAC数は減少しません。動的なインデックス計算によって逆に遅くなる可能性もあります。

14 KiB程度のテーブルであれば、最初は対称性を展開した状態でGPUに渡す方がよいでしょう。

## **9. フィルターの学習方法**

ニューラルネットワークを学習する必要はありません。各Hashに対して独立した最小二乗問題を解きます。

LRパッチを \\(X\\)、対応する4個のHRピクセルを \\(Y\\) とすると、

\\[ X\in\mathbb{R}^{N\times25} \\]

\\[ Y\in\mathbb{R}^{N\times4} \\]

\\[ W\in\mathbb{R}^{25\times4} \\]

正則化付き最小二乗法では、

\\[ W=(X^TX+\alpha I)^{-1}X^TY \\]

となります。

実装上は全パッチをメモリに保持する必要はなく、Hashごとに以下を蓄積するだけです。

\\[ Q_k=\sum X_k^TX_k \\]

\\[ V_k=\sum X_k^TY_k \\]

```
import numpy as npANGLE_BINS = 12STRENGTH_BINS = 3COHERENCE_BINS = 2HASH_COUNT = (    ANGLE_BINS *    STRENGTH_BINS *    COHERENCE_BINS)TAPS = 25PHASES = 4Q = np.zeros(    (HASH_COUNT, TAPS, TAPS),    dtype=np.float64)V = np.zeros(    (HASH_COUNT, TAPS, PHASES),    dtype=np.float64)counts = np.zeros(HASH_COUNT, dtype=np.int64)def accumulate(hash_id, patches, targets):    Q[hash_id] += patches.T @ patches    V[hash_id] += patches.T @ targets    counts[hash_id] += len(patches)
```

### **DC成分の保存**

ゲーム用途では、平坦な領域の輝度が変化しないことが重要です。

そこで各位相のフィルターに対して、

\\[ \sum_i W\_{i,p}=1 \\]

という制約を加えます。

```
def solve_filter(q, v, regularization=1e-4):    taps = q.shape[0]    scale = max(np.trace(q) / taps, 1e-12)    a = q + regularization * scale * np.eye(taps)    ones = np.ones((taps, 1))    w = np.linalg.solve(a, v)    z = np.linalg.solve(a, ones)    correction = (        1.0 - ones.T @ w    ) / (ones.T @ z)    return w + z @ correction
```

これによって、定数入力に対して定数出力を維持するフィルターを生成できます。FP16に変換した後も係数和の誤差を検証します。

学習サンプルが不足するHashについては、隣接Binや全体の学習済みフィルターへのフォールバックも必要です。

## **10. 輝度と色差の分離**

RGBそれぞれにフィルタリングを行うと演算量が3倍になります。

そこで、輝度だけをRAISRで復元し、色差成分はBilinearで補間する構成にします。

```
static const float3 LUMA_WEIGHTS =
    float3(0.2126f, 0.7152f, 0.0722f);

float GetLuma(float3 color)
{
    return dot(color, LUMA_WEIGHTS);
}

float3 ReconstructColor(
    float3 bilinearColor,
    float reconstructedLuma)
{
    float baseLuma = GetLuma(bilinearColor);

    return bilinearColor +
           (reconstructedLuma - baseLuma);
}
```

この方式は簡単な輝度置換ですが、高彩度のエッジでは色にじみや色域外の値が発生する可能性があります。

高品質版ではYCoCg変換や、RGB全チャンネルへの適応フィルタリングも比較対象にします。

## **11. リアルタイムレンダリング特有の問題**

静止画像向けのRAISRをゲームに適用する場合、PSNRやSSIMだけでは評価が不十分です。

| 問題                  | 対策                          |
| ------------------- | --------------------------- |
| Ringing             | Neighborhood Clamp          |
| Halo                | 輝度差分の制限                     |
| Flickering          | Hash境界の安定化                  |
| Shimmering          | 時間方向の評価・学習                  |
| Noise amplification | Strengthに応じたBlend           |
| HDRの輝度依存性           | Tone Mapping後の処理、またはHDR専用学習 |
| UIの文字崩れ             | UI合成前にアップスケール               |
| 位相のずれ               | 学習時と実行時の座標規約を統一             |

特にHashがフレームごとに変化すると、適用されるフィルターが突然切り替わります。

これはゲーム用途で無視できない問題です。

初期実装ではCensus Transformを省略して、軽量なNeighborhood Clampを採用します。

```
float LimitOvershoot(
    float filtered,
    float localMin,
    float localMax,
    float allowance)
{
    float range = localMax - localMin;

    return clamp(
        filtered,
        localMin - range * allowance,
        localMax + range * allowance
    );
}
```

オリジナルRAISRではCensus Transformを用いたブレンディングやBack Projectionも利用されていますが、リアルタイム版では追加コストと画質改善効果を個別に検証したいところです。

## **12. 学習データセット**

ゲーム向けのアップスケーラーなら、一般的な写真だけで学習するより、実際のレンダリング画像を学習データに含めるべきです。

| Dataset             | 用途                    |
| ------------------- | --------------------- |
| DIV2K               | 基本的な超解像性能             |
| Flickr2K            | 自然画像の多様性              |
| Game Screenshots    | ゲーム固有の画像特徴            |
| Synthetic Geometry  | 直線、斜線、細線              |
| Procedural Patterns | 周波数特性の評価              |
| Rendered Sequences  | Temporal Stabilityの評価 |
| HDR Render Targets  | HDR対応時の学習             |

特に重要なのは、HR画像を縮小して作ったLR画像と、実際に低解像度でレンダリングした画像では、画像特性が異なる点です。

最終的には同一カメラ・同一シーンを異なる解像度でレンダリングし、ペア画像を収集する構成が望ましいです。

## **13. プロジェクト構成案**

Pythonで学習し、C++とDirect3D 12で検証する独立したプロジェクトにすると扱いやすいと思います。

```
RAISR/
├── training/
│   ├── dataset.py
│   ├── degradation.py
│   ├── structure_tensor.py
│   ├── hashing.py
│   ├── accumulate.py
│   ├── solve.py
│   ├── train.py
│   └── export.py
├── reference/
│   ├── original_raisr.py
│   └── polyphase_raisr.py
├── shaders/
│   ├── RAISR.hlsl
│   ├── RAISRCommon.hlsli
│   ├── RAISRHash.hlsli
│   ├── RAISRFilter.hlsli
│   └── RAISRColor.hlsli
├── runtime/
│   ├── RAISR.h
│   ├── RAISR.cpp
│   └── RAISRWeights.h
├── samples/
│   └── D3D12/
├── models/
│   ├── ultra_fast.bin
│   ├── fast.bin
│   ├── balanced.bin
│   └── quality.bin
├── benchmarks/
├── tests/
├── docs/
└── CMakeLists.txt
```

## **14. 開発ロードマップ**

Coding Agentに指示できる単位に分割するなら、次の構成がよいでしょう。

| Phase    | 実装内容                          |
| -------- | ----------------------------- |
| Phase 0  | Original RAISRのCPUリファレンス実装    |
| Phase 1  | LR Direct Polyphase Filterの実装 |
| Phase 2  | 学習パイプラインとデータセット構築             |
| Phase 3  | HLSL Compute Shader実装         |
| Phase 4  | Direct3D 12検証アプリケーション         |
| Phase 5  | Filter Size / Hash Countの探索   |
| Phase 6  | Groupshared Memory最適化         |
| Phase 7  | FP16・メモリレイアウト最適化              |
| Phase 8  | Hash計算の高速化                    |
| Phase 9  | Artifact Suppression          |
| Phase 10 | Game Rendering Datasetによる再学習  |
| Phase 11 | Temporal Stability評価          |
| Phase 12 | 任意倍率アップスケーリング対応               |
| Phase 13 | Benchmark・SDK化・ドキュメント         |

## **15. パフォーマンス目標**

1080pから4Kへの2倍アップスケーリングを基準とします。

| Profile    | GPU処理時間の目標 |
| ---------- | ---------- |
| Ultra Fast | 0.25 ms以下  |
| Fast       | 0.5 ms以下   |
| Balanced   | 0.75 ms以下  |
| Quality    | 1.5 ms以下   |

RTX 4070 Ti SUPERを初期の検証環境にするのであれば、これらを暫定的な開発目標として設定できます。実測値ではありません。

比較対象には以下を用意したいです。

- Bilinear
- Bicubic
- Lanczos
- AMD FSR 1 EASU / RCAS
- NVIDIA Image Scaling
- Original RAISR
- Optimized RAISR

画質、GPU Timestamp、VGPR使用量、Occupancy、LDS使用量、キャッシュ効率を測定し、画質と速度のPareto Frontierから最適な構成を決定します。

## **16. 初期実装の推奨仕様**

## **RAISR GPU — Balanced v0.1**

初期プロトタイプのターゲット仕様

Graphics API

Direct3D 12

Shader Model

6.2以上

Upscale factor

2×

Filter domain

Low Resolution

Filter size

5×5

Gradient window

3×3

Angle bins

12

Strength bins

3

Coherence bins

2

Hash count

72

Filter count

288

Weight format

FP16

Accumulation

FP32

Filter memory

14.06 KiB

Thread group

8×8

Output / thread

4 pixels

Compute dispatch

1 passを目標

Intermediate texture

なしを目標

今回の設計では、2倍固定倍率、Direct3D 12、輝度のみのフィルタリングを初期仕様として仮定しました。また、提示したHLSLは主要部分の実装例であり、完全な実行可能シェーダーではなく、学習・コンパイル・GPU実測もまだ行っていません。

**このプロジェクトで最も効果が期待できるのは、フィルター個数の削減よりも、LR空間でのPolyphase Filterと4ピクセル同時生成です。**

まずはオリジナルRAISRをリファレンスとして確立し、その後にLR直接復元方式へ移行することで、各最適化による画質の変化とパフォーマンスの改善を定量的に評価できると思います。
