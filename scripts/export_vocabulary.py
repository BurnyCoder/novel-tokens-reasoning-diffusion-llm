"""Export the initialization checkpoint's actual tokenizer IDs for model-free reporting."""
import json
import re
from novel_tokens.runtime import RESULTS,STORE,save_json


def main():
    folder=STORE/"checkpoints/cups-init-17"
    config=json.loads((folder/"experiment.json").read_text("utf-8"))
    tokenizer=json.loads((folder/"tokenizer.json").read_text("utf-8"))
    symbols=[{"id":row["id"],"token":row["content"]} for row in tokenizer["added_tokens"] if re.fullmatch(r"<\|z\d\d\|>",row["content"])]
    if [row["id"] for row in symbols]!=config["ids"]:
        raise ValueError("Saved vocabulary numbering differs from model metadata.")
    save_json(RESULTS/"vocabulary.json",{"model":config["model"],"revision":config["revision"],"tied":config["tied"],"symbols":symbols})


if __name__=="__main__":
    main()
