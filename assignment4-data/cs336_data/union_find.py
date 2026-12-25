from cs336_data.document import Document


class UnionFind:
    def __init__(self, documents: list[Document]):
        # a mapping from document, to its root node
        self.parent = {
            i : i for i in range(len(documents))
        }

    def find(self, doc_id: int) -> int:
        while self.parent[doc_id] != doc_id:
            self.parent[doc_id] = self.parent[self.parent[doc_id]]
            doc_id = self.parent[doc_id]

        return doc_id

    def union(self, document1: int, document2: int):
        self.parent[self.find(document2)] = self.find(document1)
