"""BM25（char 2-gram）实现，供建索引与服务端共用。

单独一个模块的原因：pickle 反序列化要求类能被 import 到，
如果类定义在建索引脚本的 __main__ 里，服务端启动时会 AttributeError。
"""
import numpy as np
import re


def norm_tokens(text):
    text = re.sub(r"\s+", "", text)
    return [text[i:i + 2] for i in range(len(text) - 1)] or [text]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tokenized = [norm_tokens(d) for d in docs]
        self.doc_len = np.array([len(t) for t in self.tokenized], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean())
        df, postings = {}, {}
        for i, toks in enumerate(self.tokenized):
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items():
                df[t] = df.get(t, 0) + 1
                postings.setdefault(t, []).append((i, c))
        n = len(docs)
        self.idf = {t: float(np.log(1 + (n - d + 0.5) / (d + 0.5))) for t, d in df.items()}
        self.postings = postings
        self.n = n

    def search(self, query, topk=20):
        scores = np.zeros(self.n, dtype=np.float32)
        for t in norm_tokens(query):
            plist = self.postings.get(t)
            if not plist:
                continue
            idf = self.idf[t]
            for doc, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc] / self.avgdl)
                scores[doc] += idf * tf * (self.k1 + 1) / denom
        top = np.argpartition(-scores, min(topk, self.n - 1))[:topk]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
