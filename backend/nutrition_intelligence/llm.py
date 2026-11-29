import os


class MissingOpenAIKey(RuntimeError):
    """The server has no configured OpenAI API key."""


def generate_response(prompt):
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        try:
            import config
        except ModuleNotFoundError as error:
            if error.name != "config":
                raise
        else:
            api_key = str(getattr(config, "OPENAI_API_KEY", "") or "").strip()

    if not api_key:
        raise MissingOpenAIKey("Set OPENAI_API_KEY before starting Flask.")

    from openai import OpenAI

    with OpenAI(api_key=api_key) as client:
        response = client.responses.create(model="gpt-5.5", input=prompt)
        return response.output_text


if __name__ == "__main__":
    print(generate_response("What foods are high in protein?"))
