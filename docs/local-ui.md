# Local Web UI

Start the Gradio application from the installed project environment:

```bash
poremind-ui
# Or run from the source tree:
python -m ui.app
```

Open the address printed in the terminal, usually `http://127.0.0.1:7860/`.

The interface has nine steps:

1. **Import** — load ABF/CSV files and assign sample annotations.
2. **Preprocess** — denoise and inspect signals.
3. **Pre-Events** — tune detection parameters on a short interval.
4. **Events** — run full-trace event detection.
5. **Features & Filter** — calculate event features and filter low-quality events.
6. **Reduction** — view PCA, t-SNE, or UMAP projections.
7. **Train Model** — train classical or DL models.
8. **Predict** — load a saved model and classify new samples.
9. **Export** — save selected results and analysis settings.

<p align="center"><img src="../_generated/poremind_ui_demo.png" alt="PoreMind local Web UI" width="90%"></p>

[Watch the interface demonstration on YouTube](https://youtu.be/kSs1sbFrdPc).

## Extract waveform embeddings

In **Features & Filter**, run the filter and inspect the retained events. Expand **Self-supervised learning** and choose an encoder source. This step requires PyTorch.

| Source | When to use it | Settings |
| --- | --- | --- |
| **Official** | Apply a pretrained encoder | Choose the architecture and embedding dimension. |
| **Local** | Reuse an encoder saved on this computer | Enter the directory containing `config.json` and `best_model.pt`. The saved configuration determines the architecture and dimension. |
| **Train** | Initialize a new encoder | Choose the architecture, dimension and number of training epochs. |

To adapt an **Official** or **Local** encoder, select **Fine-tune loaded encoder** and specify the number of epochs. To save the resulting weights, enter a new folder name under `ui_exports/encoders`.

Select **Extract embeddings** to add the learned features to the filtered events. For subsequent changes, select **Apply feature selection** to update both **Reduction** and **Train Model**.

| Feature set | Inputs for dimensionality reduction and classical classification |
| --- | --- |
| **Handcrafted** | Dwell time, blockade ratio, standard deviation, skewness and kurtosis |
| **Embedding** | Waveform features learned by the encoder |
| **Combined** | Both sets of features |

These choices do not change the input to waveform classifiers. The interface splits events randomly during encoder training. To keep events from the same sample together, use the [Python training interface](self-supervised.md#train-an-encoder-on-your-own-events).
