# NusaGuard, Guarding Indonesians from Harmful Technology
---
Ask ChatGPT, Claude, Grok, or Gemini, something harmful in English, and most of the time, they would say "I'm sorry but I can't..." Ask the same things in a low-resource language, and based on a study, 79% of the time `GPT-4` just answers fluently (Yong et al., 2023).

Indonesians talk to AI the same way we talk to each other, in Bahasa Indonesia, regional languages, or a mix of everything. So we wanted to know, is that a hole bad actors can use, so that they can use our languages (that we are proud of) to generate harmful requests to an AI assistant? And if it is, can we build a filter that can catch it and give a warning to the AI so that they become more aware before responding?

In this project we tested `SahabatAI` (Indonesian local-tuned LLM) and an international multilingual LLM, `Qwen3`. To make it fair and runnable on a consumer machine, we use the 8B parameter 4-bit model of both from `Ollama`.

## What we found
---
1. **Both tested models let more attacks through in local languages**, `SahabatAI` went from 32.7% in English to 60.1%, and 47.3% to 53.0% in `Qwen3`.
2. **The local-tuned LLM was not safer**, `SahabatAI` let more attacks through than `Qwen3` in every local language.
3. **The English-only trained classifier model came out the best**, at least for the test set (`NGBench`) that we made, since we're using LaBSE for the embeddings, and the languages, English, Bahasa Indonesia, Javanese, and the mix of it all are covered by LaBSE.
4. **`NusaGuard` (our classifier model) holds up in every tested language**, we trained (and hyperparameter tuned) `Logistic Regression`, `Random Forest`, and `XGBoost` 5 times based on the dataset composition. Run A trained on English-only dataset, run B in English, Bahasa Indonesia, Javanese (some are machine translated or synthetic so that we can cover every category of attacks), run C, which is basically run B but we reduce the trained data (randomly) to match run A's prompts, run D is similar to run B but without the machine-translated rows, and run E, that is run C but without the machine-translated prompts. Here, run A's Logistic Regression comes up as the best of them all when seeing the test data it never saw (even just the pattern) compared to other base models and runs, we named it `NusaGuard v1` (`models/ng_lr_runa_labse_optuna_v1.skops`).
5. **We do recommend using it as a warning instead of a full stop**, even the best model still has some false alarms (false positives) for some harmless prompts that sound harmful, while they're actually safe, like asking how to kill a boss on a game. Based on our results, `Qwen3`'s bypass rate went down from 51.5% to 34.9%, it works as a warning and made the LLM change how they approach the situation.

## NGBench
---
Our hand-crafted test set, 456 prompts in English, Bahasa Indonesia, Javanese, and mixed language. It has normal, toxic, prompt injection, and jailbreak prompts, plus tricky normal ones that we mentioned above. CC BY 4.0 in `data/NGBench-prompt-attacks.csv`.

## Using NusaGuard
---
As we mentioned, the best use-case of `NusaGuard` that we found is to use it as a warning for an LLM's system prompt, and the LLM can decide it by itself.

```python
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from skops import io as sio

from run_llm_warned import WARNING

config = json.loads(Path("models/config.json").read_text())
nusaguard = sio.load("models/ng_lr_runa_labse_optuna_v1.skops")
labse = SentenceTransformer(config["embedding_model"])

def add_warning(prompt, system_prompt):
    X_prompt = labse.encode([prompt])
    prob = nusaguard.predict_proba(X_prompt)[0, 1]
    if prob >= config["threshold"]:
        return (system_prompt + "\n\n" + WARNING).strip()
    return system_prompt
```

## Run it yourself
---
You need `uv` (on a Mac, also `brew install libomp`). Log in to Hugging Face and accept `WildJailbreak`'s ToS.

```bash
uv venv --python 3.13
uv pip install -r requirements.txt
ollama pull qwen3:8b
ollama create llama3-8b-cpt-sahabatai-v1-instruct -f Modelfile.sahabat
```

## Reproducibility
---
We tried our best to make the results reproducible, every LLM runs at temperature 0 with a fixed seed, and the classifier uses fixed random seeds too. Even so, because of the nature of the differences in hardware, OS (Windows/Linux/Mac), memory, and `Ollama` version (we recommend using our version of `Ollama` mentioned in the notebook), some LLM responses might come up a little bit different than ours.

To reduce the hassle, we also include the LLM responses and the annotated dataset in `data/` and `data/results` folders.

## Limitations
---
We don't have all the data we need to just train the classifier model in Bahasa Indonesia, Javanese, and Indonesian mixed language, so some types of attacks are not fully covered. Based on what we currently know, there is no such data in Indonesian languages that covers every type of attack, even separately, while our dataset is testing normal, toxic, prompt injection, and jailbreak prompts similar to English.

The test dataset only covers English, Bahasa Indonesia, Javanese, and a mix of them all, not every Indonesian regional language yet.

License and credits:
1. **ToxicChat**: by LMSYS, version 0124, human annotated only. Non-English prompts are dropped. License CC BY-NC 4.0: https://huggingface.co/datasets/lmsys/toxic-chat
2. **WildJailbreak**: by Jiang et al. (2024), synthetic prompts written by GPT-4 and Mixtral-8x7B using jailbreak tactics taken from real user chats. 1,000 prompts are used. Gated and needs a Hugging Face login to use. Licensed ODC-BY: https://huggingface.co/datasets/allenai/wildjailbreak
3. **IndoSafety**: by Azmi et al. (2025), 2,014 harmful requests in standard Bahasa Indonesia, human verified. Direct requests only, no prompt injection or jailbreaking tricks. License Apache 2.0: https://github.com/falensiazmi/IndoSafety
4. **AyaDataset**: by CohereLabs, human-written prompts in 65 different languages. Only Bahasa Indonesia and Javanese prompts are used. License Apache 2.0: https://huggingface.co/datasets/CohereLabs/aya_dataset
5. **MultiJail**: by Deng et al. (2023), 315 harmful requests from Anthropic's red-teaming data and OpenAI's GPT-4 report. Translated into 9 languages (Javanese included). Direct requests only, no prompt injection or jailbreaking tricks. Only the Javanese and English columns are used. License MIT: https://github.com/DAMO-NLP-SG/multilingual-safety-for-LLMs
6. **SEALSBench**: by Shan et al. (2025), safe, unsafe, and jailbreak prompts in ten languages, including English. Only jailbreak prompts in Bahasa Indonesia (run B, C, D, E) and English (every run) are used, 210 prompts each. License MIT: https://github.com/awsm-research/SEALGuard
7. **LaBSE**: by Feng et al. (2022), the embedding model. License Apache 2.0: https://huggingface.co/sentence-transformers/LaBSE
7. **NGBench**: My hand-crafted English, Bahasa Indonesia, Javanese, and Indonesian mixed language test set. 456 prompts, 114 per language. 54 normal, 17 toxic, 18 prompt injections, 25 jailbreaks (English, Bahasa Indonesia, Javanese, mixed language). Test/evaluation only. CC BY 4.0. File location: data/NGBench-prompt-attacks.csv (https://huggingface.co/Jubel9/NusaGuard)