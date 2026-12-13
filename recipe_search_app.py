import gradio as gr
import pandas as pd
import reciper_search_starter as rs


def run_search(query, ranker):
    
    if not query.strip():
        return "Type something to search.", None
    results = rs.search(query, ranker, k=5)
    if not results:
        page = f"### No results for '{query}'\nTry a different word. Why do you think nothing matched?"
    else:
        page = f"_{len(results)} results, ranked by **{ranker}**_\n\n"
        for title, score in results:
            page += f"### {title}\n...{rs.snippet(title, query, bold=True)}...  \n`score {score:.3f}`\n\n"

    # Explain the maths for every word in the query
    rows = []
    for term in dict.fromkeys(rs.tokenize(query)):          # unique, in order
        posting = rs.INDEX.get(term, {})
        rows.append([term, f"{len(posting)}/{rs.N}", round(rs.idf(term), 2),
                     ", ".join(rs.RECIPES[d][0] for d in posting) or "-"])
    explain = pd.DataFrame(rows, columns=["word", "in articles", "IDF", "found in"])
    return page, explain


with gr.Blocks(title="Mini Search Engine") as demo:
    gr.Markdown("# Mini Search Engine\nSwitch rankers and watch the results change.")
    with gr.Row():
        query = gr.Textbox(label="Search", value="the colours of the rainbow", scale=3)
        ranker = gr.Radio(list(rs.RANKERS), value="TF-IDF", label="Ranker", scale=2)
    with gr.Row():
        with gr.Column(scale=3):
            page = gr.Markdown()
        with gr.Column(scale=2):
            gr.Markdown("**Under the hood:** how rare is each word?")
            explain = gr.Dataframe()
    gr.Examples([
    ["how to make margherita pizza"],
    ["ingredients for chocolate milkshake"],
    ["how to prepare honey pancakes"],
    ["easy chocolate cake in a mug"],
    ["how to make paneer pizza toast"],
    ["how to prepare a vegetable sandwich"],
    ["how to cook masala maggi"],
    ["healthy salad made with fresh fruits"],
    ["how to make vegetable fried rice"],
    ["banana and milk smoothie recipe"],
    ["the"]
], inputs=query)

    inputs = [query, ranker]
    outputs = [page, explain]
    for trigger in (query.submit, ranker.change):
        trigger(run_search, inputs, outputs)
    demo.load(run_search, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
