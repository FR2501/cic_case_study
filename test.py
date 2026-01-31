import json

from openai import OpenAI

CONFIG_PATH = "config.json"
with open(CONFIG_PATH, "rb") as f:
    config = json.load(f)

api_key = config['openai_api_key']
base_url = config['openai_base_url']

client = OpenAI(api_key=api_key, base_url=base_url)

print(client.models.list())