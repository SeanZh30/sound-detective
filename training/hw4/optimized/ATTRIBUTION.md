# Pretrained encoder attribution

The frozen encoder is derived from **Cnn6_mAP=0.343.pth** by Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang and Mark D. Plumbley.

- Source: https://zenodo.org/records/3987831 (DOI 10.5281/zenodo.3987831).
- Original checkpoint MD5: `e25e26b84585b14c7754c91e48efc9be`.
- Model weights license: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/.
- Paper: *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*, https://arxiv.org/abs/1912.10211.
- Code adaptation license: MIT; see `third_party/PANNs-LICENSE` at repository root.

Changes: export the frozen feature-extraction parameters without the AudioSet classifier; apply the existing fc1 projection to global and four temporal max-plus-mean pools; train separate UrbanSound8K heads. The AudioSet encoder weights are not updated. This is not the HW2 six-class fine-tuned checkpoint. No author endorsement is implied.

The externally pretrained encoder was not audited for possible audio-content overlap with UrbanSound8K. The source-purge guarantees apply to the supervised UrbanSound8K partitions, not to the external pretraining corpus.
