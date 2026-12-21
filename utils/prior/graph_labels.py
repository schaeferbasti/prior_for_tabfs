"""TabICLv2 graph prior with feature-relevance labels read from the causal graph.

TabICLv2's ``graph_scm`` prior (``tabicl.prior``) samples a random DAG, assigns every feature
column and the target to a node and propagates values through the graph. The released code
throws the graph away. This module re-implements the two methods that do so, so that every
generated table also comes with one label per feature column:

    2  in the target's Markov blanket: the target's own node, a parent, a child, or another
       parent of a child (the smallest set of nodes that makes y independent of all others)
    1  dependent on the target according to the graph (shares an ancestor with it), but not
       in the Markov blanket: carries information that the blanket already contains
    0  independent of the target according to the graph (pure noise for this task)
   -1  padding (no feature in this position)

The labels are structural: an edge whose random function nearly ignores its input still
counts. Check them against a model-based importance (e.g. ``utils/fs/fs.py``) on a sample
before relying on them.

Tested against ``tabicl==2.2.1``. Only ``LabeledGraphSCM.__call__`` and
``LabeledGraphPrior.generate_dataset`` copy upstream code; if tabicl changes those methods,
update the copies (they are marked ``# upstream``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from tabicl.prior._dataset import GraphPrior, should_filter
from tabicl.prior._graph_scm import GraphSCM
from tabicl.prior._reg2cls import outlier_removing, standard_scaling
from tabicl.prior.graph_lib._base import Context, Dataset, DatasetProperties, FeatureSpec
from tabicl.prior.graph_lib._dataset import RandomDataset, check_x_y_ancestors_overlap
from tabicl.prior.graph_lib._graph import RandomDAG
from tabicl.prior.graph_lib._graph_function import RandomGraphFunction
from tabicl.prior.graph_lib._properties import sample_categorical_sizes

PAD_LABEL = -1
INDEPENDENT, DEPENDENT, MARKOV_BLANKET = 0, 1, 2


def relevance_per_node(graph: List[List[int]], target_nodes: List[int]) -> np.ndarray:
    """Relevance of every node for the target (0, 1 or 2, see the module docstring).

    :param graph: parents of each node; parents always have a lower index than their child
        (as produced by ``RandomCauchyDAG``).
    :param target_nodes: nodes that hold the target (usually one).
    """
    n = len(graph)
    children: List[List[int]] = [[] for _ in range(n)]
    for child, parents in enumerate(graph):
        for p in parents:
            children[p].append(child)

    # ancestors[i] = set of ancestors of i, including i itself
    ancestors: List[set] = [set() for _ in range(n)]
    for i in range(n):  # parents come first, so their sets are complete
        ancestors[i].add(i)
        for p in graph[i]:
            ancestors[i] |= ancestors[p]

    target_ancestors = set().union(*(ancestors[t] for t in target_nodes))
    blanket = set(target_nodes)
    for t in target_nodes:
        blanket.update(graph[t])
        for c in children[t]:
            blanket.add(c)
            blanket.update(graph[c])

    relevance = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if i in blanket:
            relevance[i] = MARKOV_BLANKET
        elif ancestors[i] & target_ancestors:  # d-connected given the empty set
            relevance[i] = DEPENDENT
    return relevance


class LabeledRandomDataset(RandomDataset):
    """``RandomDataset`` that also stores which node each feature was read from."""

    def sample(self, data_prop: DatasetProperties) -> Dataset:
        # upstream: tabicl.prior.graph_lib._dataset.RandomDataset.sample (tabicl 2.2.1),
        # changed only to pass node_feature_specs to the returned Dataset.
        while True:
            n_nodes = self.sampler.randint("n_nodes", self.config.min_n_nodes, self.config.max_n_nodes + 1, use_log=True)
            graph = RandomDAG(self.context).sample(n_nodes)

            node_feature_specs: List[Dict[str, FeatureSpec]] = [dict() for _ in range(n_nodes)]

            feature_groups = list(set(spec.group for spec in data_prop.feature_specs.values()))
            for feature_group in feature_groups:
                feature_specs = {
                    key: value for key, value in data_prop.feature_specs.items() if value.group == feature_group
                }
                if self.config.subsample_feature_nodes:
                    n_feature_nodes = self.sampler.randint("n_feature_nodes", 1, n_nodes + 1)
                    feature_nodes = np.random.permutation(n_nodes)[:n_feature_nodes]
                else:
                    feature_nodes = np.arange(n_nodes)
                feature_node_idxs = np.random.choice(feature_nodes, replace=True, size=len(feature_specs))

                for idx, (feature_name, feature_spec) in enumerate(feature_specs.items()):
                    node_feature_specs[feature_node_idxs[idx]][feature_name] = feature_spec

            if (not self.config.filter_unpredictable_graphs) or check_x_y_ancestors_overlap(graph, node_feature_specs):
                break

        graph_func = RandomGraphFunction(self.context, dag=graph, node_feature_specs=node_feature_specs)

        n_samples = data_prop.n_train + data_prop.n_test
        if self.config.ensure_iid:
            graph_func(n_samples)
        tensors = graph_func(n_samples)
        return Dataset(tensors=tensors, feature_specs=data_prop.feature_specs, graph=graph,
                       n_train=data_prop.n_train, node_feature_specs=node_feature_specs)


def feature_labels_in_column_order(ds: Dataset) -> np.ndarray:
    """Relevance label of every x column, in the column order of ``GraphSCM`` before permutation.

    ``GraphSCM`` concatenates ``x_cat`` then ``x_num``; ``Dataset.get_concat_tensors`` fills each
    in the iteration order of ``feature_specs``.
    """
    graph = ds.kwargs["graph"]
    node_of = {name: node for node, specs in enumerate(ds.kwargs["node_feature_specs"]) for name in specs}
    target_nodes = sorted({node_of[n] for n, s in ds.feature_specs.items() if s.group == "y"})
    relevance = relevance_per_node(graph, target_nodes)

    x_specs = [(n, s) for n, s in ds.feature_specs.items() if s.group == "x"]
    cat = [relevance[node_of[n]] for n, s in x_specs if s.cat_size > 1]
    num = [relevance[node_of[n]] for n, s in x_specs if s.cat_size <= 1]
    return np.asarray(cat + num, dtype=np.int64)


class LabeledGraphSCM(GraphSCM):
    """``GraphSCM`` that returns ``(X, y, labels)``; ``labels`` has shape ``(max_features,)``."""

    def __call__(self) -> Tuple[Tensor, Tensor, Tensor]:
        # upstream: tabicl.prior._graph_scm.GraphSCM.__call__ (tabicl 2.2.1), changed to use
        # LabeledRandomDataset and to permute and pad the labels like the columns.
        context = Context(config=self.config, device=self.device)
        properties = DatasetProperties(
            n_train=self.seq_len,
            n_test=0,
            cat_sizes={
                "x": sample_categorical_sizes(self.num_features, context, max_cat_size=200),
                "y": [0 if self.regression else self.num_classes],
            },
        )
        ds = LabeledRandomDataset(context).sample(properties)
        data = ds.get_concat_tensors()
        labels = torch.from_numpy(feature_labels_in_column_order(ds)).to(self.device)

        X_cat = data.get("x_cat", None)
        X_num = data.get("x_num", None)
        if X_cat is not None and X_num is not None:
            X = torch.cat([X_cat, X_num], dim=-1)
        elif X_cat is not None:
            X = X_cat
        elif X_num is not None:
            X = X_num
        else:
            raise ValueError("No features found in dataset")
        if X.shape[-1] != labels.shape[0]:
            raise RuntimeError(f"{X.shape[-1]} columns but {labels.shape[0]} labels: column order assumption broken")

        X = outlier_removing(X.float(), threshold=4)
        X = standard_scaling(X)

        if self.permute_features:
            feat_perm = torch.randperm(self.num_features, device=self.device)
            X = X[..., feat_perm]
            labels = labels[feat_perm]

        if self.num_features < self.max_features:
            X = F.pad(X, (0, self.max_features - self.num_features), mode="constant", value=0.0)
            labels = F.pad(labels, (0, self.max_features - self.num_features), value=PAD_LABEL)

        if self.regression:
            y = data["y_num"]
            y = outlier_removing(y.float(), threshold=4)
            y = standard_scaling(y)
            y = y.view(-1)
        else:
            y = data["y_cat"].view(-1)
            if self.permute_labels:
                class_perm = torch.randperm(self.num_classes, device=self.device)
                y = class_perm[y.long()]

        if torch.any(torch.isnan(X)) or torch.any(torch.isnan(y)):
            X = torch.zeros_like(X)
            y = torch.full_like(y, -100.0)
            labels = torch.full_like(labels, PAD_LABEL)

        return X, y, labels


class LabeledGraphPrior(GraphPrior):
    """``GraphPrior`` whose ``get_batch`` also returns feature-relevance labels.

    ``get_batch`` returns ``(X, y, d, seq_lens, train_sizes, labels)`` with ``labels`` of shape
    ``(B, self.max_features)``, aligned with the columns of ``X`` after constant columns were
    removed; positions ``>= d`` hold ``PAD_LABEL``.

    Upstream ``get_batch`` stacks one ``d`` per table. To reuse it unchanged,
    ``generate_dataset`` returns ``d`` as the vector ``[d, labels...]`` of fixed length
    ``1 + self.max_features``; ``get_batch`` splits it again.
    """

    def generate_dataset(self, params: Dict) -> Tuple[Tensor, Tensor, Tensor]:
        # upstream: tabicl.prior._dataset.GraphPrior.generate_dataset (tabicl 2.2.1), changed to
        # drop the labels of constant columns together with the columns.
        while True:
            X, y, labels = LabeledGraphSCM(**params)()

            d = params["num_features"]
            keep = [len(torch.unique(X[:, j])) > 1 for j in range(d)]
            d_new = int(sum(keep))
            if d_new == 0:
                continue
            X = F.pad(X[:, :d][:, keep], (0, X.shape[-1] - d_new), value=0.0)
            labels = labels[:d][torch.tensor(keep, device=labels.device)]

            X, y = X.unsqueeze(0), y.unsqueeze(0)
            if not (self.regression or self.cls_sanity_check(X, y, params["train_size"])):
                continue
            if should_filter(X[0], y[0], self.config, is_classif=not self.regression):
                continue

            labels = F.pad(labels, (0, self.max_features - d_new), value=PAD_LABEL)
            d_and_labels = torch.cat([torch.tensor([d_new], device=labels.device), labels])
            return X.squeeze(0), y.squeeze(0), d_and_labels

    @torch.no_grad()
    def get_batch(self, batch_size: Optional[int] = None):
        X, y, d_and_labels, seq_lens, train_sizes = super().get_batch(batch_size)
        return X, y, d_and_labels[:, 0], seq_lens, train_sizes, d_and_labels[:, 1:]
