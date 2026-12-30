# -*- coding: utf-8 -*-
"""合成人格数据（用于离线对照实验，**不是真实聊天记录**）。

为什么要有它：在真机上动真实聊天之前，得先证明"多通道 + 价值回放"这条链路
在可复现的假数据上确实比"混池训练"好。合成数据能给出因果清楚的对照，
真实数据只用来做最后的确认（那一步需要用户授权）。
"""
from __future__ import annotations

import random

CHAT_OPEN = ["哈哈", "行吧", "不是吧", "这也太", "emmm", "笑死", "我懂了"]
CHAT_TAIL = ["啊", "呀", "吧", "呢", "？", "！", "整"]
CHAT_BODY = ["今天这个课真的上不动", "下午去打球吗", "这个 bug 我看了半天",
             "食堂那个窗口又排长队", "明天早点起", "这电影一般般", "你说得对"]
ESSAY_OPEN = ["因此", "综上", "由此可见", "并非", "首先", "毫无疑问"]
ESSAY_BODY = ["这一现象并非孤立存在，而是多种因素共同作用的结果",
              "本文试图从三个层面讨论该问题的成因与影响",
              "值得注意的是，多因素叠加使得结论具有情境依赖性",
              "无论是制度设计还是个体选择，都受到结构性条件约束"]
TECH_BODY = ["显存只剩 1000 MiB，batch 得调小", "延迟从 118 ms 降到 176 ms 之间波动",
             "这个 token 分布看起来像是缓存没命中", "并发一高，调度就开始排队"]

CONTACTS = ["阿哲", "晓雨", "老妈", "老师"]
SCENES = ["wechat_daily", "tech_chat", "intimate"]


def _chat_text(rng, scene):
    body = rng.choice(TECH_BODY if scene == "tech_chat" else CHAT_BODY)
    return "%s%s%s" % (rng.choice(CHAT_OPEN), body, rng.choice(CHAT_TAIL))


def _essay_text(rng):
    return "%s，%s，%s。" % (rng.choice(ESSAY_OPEN), rng.choice(ESSAY_BODY), rng.choice(ESSAY_OPEN))


def make(seed=0, n_sessions=10, per_session=6):
    """返回 {records, eval_sessions, spam_marker}。records 里混入了真实数据里常见的脏样本。"""
    rng = random.Random(seed)
    records = []
    sessions = ["s%d" % i for i in range(n_sessions)]

    for si, sess in enumerate(sessions):
        contact = CONTACTS[si % len(CONTACTS)]
        scene = SCENES[si % len(SCENES)]
        for j in range(per_session):
            # 聊天（本人）
            text = _chat_text(rng, scene)
            records.append({"text": text, "source": "chat", "author": "self",
                            "register": "colloquial", "session": sess,
                            "contact": contact, "scene": scene,
                            "prompt": rng.choice(["在吗", "今天怎么样", "这个怎么弄"])})
            # 对方
            records.append({"text": _chat_text(rng, scene), "source": "chat", "author": "other",
                            "register": "colloquial", "session": sess,
                            "contact": contact, "scene": scene})
            # 作文（每 3 条一次）
            if j % 3 == 0:
                records.append({"text": _essay_text(rng), "source": "essay", "author": "self",
                                "register": "formal", "session": sess,
                                "contact": None, "scene": "formal_article"})
        # 噪声：自动回复 / 纯媒体 / 引用错配 / 重复刷屏
        records.append({"text": "此消息为自动回复，请稍后联系", "source": "chat", "author": "self",
                        "register": "colloquial", "session": sess, "contact": contact,
                        "scene": scene})
        records.append({"text": "[图片]", "source": "chat", "author": "self",
                        "register": "colloquial", "session": sess, "contact": contact,
                        "scene": scene})
        records.append({"text": "行吧啊", "source": "chat", "author": "self",
                        "register": "colloquial", "session": sess, "contact": contact,
                        "scene": scene, "has_quote": True, "quoted_author": "other"})
        if si % 2 == 0:
            for _ in range(12):  # 低价值重复：同一句话刷 12 遍
                records.append({"text": "哈哈哈哈", "source": "chat", "author": "self",
                                "register": "colloquial", "session": sess,
                                "contact": contact, "scene": scene})

    # 人工纠错样本：AI 草稿被本人改写（只有两条，用来检验会不会被淹没）
    for k in range(2):
        sess = sessions[k]
        records.append({"text": "算了我直接说结论吧，这个先不动",
                        "draft": "我认为可以考虑暂时不进行改动。",
                        "source": "chat", "author": "self", "register": "colloquial",
                        "session": sess, "contact": CONTACTS[k], "scene": "wechat_daily",
                        "corrected": True})

    return {"records": records, "sessions": sessions}
