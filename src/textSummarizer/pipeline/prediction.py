import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

HF_MODEL = "philschmid/bart-large-cnn-samsum"


class PredictionPipeline:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(HF_MODEL)

    def predict(self, text):
        gen_kwargs = {
            "max_length": 142,
            "num_beams": 8,
            "early_stopping": True,
            "length_penalty": 2.0,
        }

        print("Dialogue:")
        print(text)

        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            padding="longest",
            return_tensors="pt"
        )

        with torch.no_grad():
            summary_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                **gen_kwargs
            )

        print("Generated token ids:", summary_ids[0].tolist())
        output = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        print("\nModel Summary:")
        print(output)

        return output
