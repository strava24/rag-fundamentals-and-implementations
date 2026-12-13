from rag_fundamentals_and_implementations.search import RAGSearch


def main():
    # Loads the saved index from faiss_store/. On the first run there isn't one,
    # so it loads everything in data/, chunks it, embeds it and saves the index.
    rag_search = RAGSearch()

    query = input("\nAsk a question: ").strip()
    if not query:
        print("No question entered.")
        return

    summary = rag_search.search_and_summarize(query, top_k=3)
    print("\nQuestion:", query)
    print("Summary:", summary)


if __name__ == "__main__":
    main()
