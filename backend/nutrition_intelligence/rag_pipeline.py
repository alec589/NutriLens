from .retriever import retrieve
from .llm import generate_response, parse_json_reply
from .validator import validate_response

# construct prompt
def build_prompt(question, food_log):

    # Search with the meals too, otherwise the same passages are retrieved for every food log.
    results = retrieve(f"{question}\n{food_log[-1000:]}")

    context = "\n\n".join(
    f"Document ID: {result['document_id']}\n"
    f"Title: {result['title']}\n"
    f"Content: {result['text']}"
    for result in results
)

    prompt = f"""
You are a nutrition assistant called NutriLens.

Use the retrieved nutrition knowledge and the user's
food log to answer the question.

User's Food Log:
{food_log}

Retrieved Nutrition Knowledge:
{context}

User Question:
{question}

## ready for diffusion model 
Return your response as a valid JSON object
with the following fields:

- nutrition_advice: A string containing nutrition advice.
- meal_name: A string containing one recommended meal.
- ingredients: A list of 4 to 6 main ingredients.
  Keep the meal simple and practical.
  Exclude minor seasonings from the main ingredient list.

- image_prompt: A concise visual description for
  Stable Diffusion 1.5.

  Follow these requirements:
  1. Keep the prompt under 60 CLIP tokens.
     Aim for approximately 30 to 40 English words.
  2. Include every main ingredient.
  3. Put the main protein and carbohydrate sources first.
  4. Describe ingredients using clear visual features,
     such as color, shape, and cooking method.
  5. Keep ingredients visually distinguishable.
  6. Put photography style and background details last.
  7. Do not introduce ingredients that are not listed.

Recommend only one meal.

Do not include Markdown or code fences.

If the information is insufficient, acknowledge the
limitation instead of inventing facts.

Do not assume portion sizes, calorie intake, allergies,
or dietary restrictions that are not provided.
"""

    return prompt, results

#connect rag and llm
def run_rag(question, food_log):

    prompt, retrieved_documents = build_prompt(
        question, food_log
    )

    answer = generate_response(prompt)

    result = parse_json_reply(answer)

    result = validate_response(result)

    result["references"] = [
        {
            "chunk_id": document["chunk_id"],
            "document_id": document["document_id"],
            "title": document["title"],
            "score": document["score"]
        }
        for document in retrieved_documents
    ]

    return result

if __name__ == "__main__":

    food_log = """
    Breakfast: Eggs and toast
    Lunch: Chicken and rice
    """

    question = input("Enter your question: ")

    result = run_rag(question, food_log)

    print("\nNutrition Advice:")
    print(result["nutrition_advice"])

    print("\nRecommended Meal:")
    print(result["meal_name"])

    print("\nIngredients:")
    for ingredient in result["ingredients"]:
        print("-", ingredient)

    print("\nImage Prompt:")
    print(result["image_prompt"])

    print("\nData Type:")
    print(type(result))

    print("\nReferences:")

    for reference in result["references"]:

        print("\nDocument ID:", reference["document_id"])
        print("Title:", reference["title"])
        print("Score:", reference["score"])