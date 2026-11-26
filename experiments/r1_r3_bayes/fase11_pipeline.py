"""Faithful reimplementation pipeline Fase 11 (TE nested + 13 LOO).

Tidak ada perbaikan tersembunyi terhadap algoritme reproduksi. Nested residual
menggunakan fungsi yang sama, tetapi mematikan early stopping outer-validation.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .metrics import CLASSES, N_CLASSES, macro_f1

SEED = 42
TE_ENTITIES = {"customer_id": 2.0, "courier_id": 10.0, "hub_id": 50.0}
SCAN_DROP18 = [
    "n_ev", "gap_mean", "gap_std", "gap_max", "gap_min", "gap_sum",
    "n_manual", "manual_rate", "scanq_mean", "scanq_min", "n_dev", "n_hub_ev",
    "n_pickup", "n_sortasi", "n_upaya_antar", "n_selesai", "n_transit", "n_keluar_hub",
]
AGG_SPEC = [
    (
        "customer_id",
        [
            "jumlah_catatan", "flag_alamat_baru", "is_cod", "has_klaim", "n_inv",
            "inv_penalty_sum", "days_pay_mean", "order_to_ship_hours", "insurance_opt",
        ],
    ),
    ("courier_id", ["has_klaim", "jumlah_catatan", "is_cod", "declared_value"]),
]
TE_NAMES = [
    f"te_{entity}_{name}"
    for entity in TE_ENTITIES
    for name in list(CLASSES) + ["n"]
]


def class_weight_vector(y_train: np.ndarray, cap: float = 3.0) -> np.ndarray:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    weights = np.full(N_CLASSES, cap, dtype=np.float64)
    np.divide(float(len(y_train)), N_CLASSES * counts, out=weights, where=counts > 0)
    return np.minimum(weights, cap)


def lgb_metric(y_true: np.ndarray, y_pred: np.ndarray):
    return "macro_f1", macro_f1(y_true, y_pred.argmax(axis=1)), True


def xgb_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pred = y_pred.reshape(len(y_true), N_CLASSES).argmax(axis=1)
    return macro_f1(y_true, pred)


@dataclass
class Fase11Context:
    root: Path
    X: np.ndarray
    y: np.ndarray
    folds: np.ndarray
    ids: np.ndarray
    codes: dict[str, tuple[np.ndarray, int]]
    inner: np.ndarray
    n_train: int
    n_test: int
    base_feature_names: list[str]

    @property
    def n_total(self) -> int:
        return self.n_train + self.n_test

    @property
    def test_indices(self) -> np.ndarray:
        return np.arange(self.n_train, self.n_total)

    @property
    def y_extended(self) -> np.ndarray:
        return np.concatenate([self.y, np.zeros(self.n_test, dtype=np.int64)])

    @property
    def model_feature_names(self) -> list[str]:
        return self.base_feature_names + TE_NAMES

    @classmethod
    def load(cls, root: str | Path, *, drop_scan: bool = True) -> "Fase11Context":
        started = time.time()
        project = Path(root).resolve()
        artifacts = project / "artifacts"
        data = project / "Task-1-Datavidia-11.0"
        folds = pd.read_csv(artifacts / "folds.csv")
        sample = pd.read_csv(data / "sample_submission.csv")
        feat_train = pd.read_parquet(artifacts / "features_train.parquet")
        feat_test = pd.read_parquet(artifacts / "features_test.parquet")
        base133 = [c for c in feat_train.columns if c not in ("shipment_id", "target", "fold")]
        if len(base133) != 133 or base133[32:50] != SCAN_DROP18:
            raise ValueError("Kontrak 133 fitur/blok scan tidak cocok")
        features = [c for c in base133 if c not in SCAN_DROP18] if drop_scan else base133
        expected_count = 115 if drop_scan else 133
        if len(features) != expected_count:
            raise ValueError(f"Jumlah fitur dasar {len(features)} != {expected_count}")
        if not np.array_equal(feat_train.shipment_id.astype(str), folds.shipment_id.astype(str)):
            raise ValueError("Train parquet dan folds tidak sejajar")
        if not np.array_equal(feat_test.shipment_id.astype(str), sample.shipment_id.astype(str)):
            raise ValueError("Test parquet dan sample submission tidak sejajar")

        key_columns = ["shipment_id", "customer_id", "courier_id", "hub_id"]
        keys = pd.concat(
            [
                pd.read_csv(data / "train" / "shipments.csv", usecols=key_columns),
                pd.read_csv(data / "test" / "shipments.csv", usecols=key_columns),
            ],
            ignore_index=True,
        )
        ids = np.concatenate(
            [feat_train.shipment_id.astype(str).to_numpy(), feat_test.shipment_id.astype(str).to_numpy()]
        )
        if not np.array_equal(keys.shipment_id.astype(str).to_numpy(), ids):
            raise ValueError("Raw shipment keys tidak sejajar dengan parquet")

        both = pd.concat([feat_train[features], feat_test[features]], ignore_index=True)
        aggregates: dict[str, np.ndarray] = {}
        aggregate_names: list[str] = []
        for entity, columns in AGG_SPEC:
            grouped = both.groupby(keys[entity].to_numpy())
            count = grouped[columns[0]].transform("size")
            for column in columns:
                name = f"agg_{entity[:4]}_{column}_loo"
                total = grouped[column].transform("sum")
                aggregates[name] = (
                    ((total - both[column]) / (count - 1))
                    .where(count > 1, np.nan)
                    .astype("float32")
                    .fillna(-1)
                    .to_numpy()
                )
                aggregate_names.append(name)
        aggregate_frame = pd.DataFrame(aggregates)
        X = np.hstack(
            [both.to_numpy(np.float32), aggregate_frame.to_numpy(np.float32)]
        )
        n_train = len(feat_train)
        n_test = len(feat_test)
        y = folds.target.to_numpy(np.int64)
        fold_values = folds.fold.to_numpy(np.int64)
        codes: dict[str, tuple[np.ndarray, int]] = {}
        for entity in TE_ENTITIES:
            entity_codes = keys[entity].astype("category").cat.codes.to_numpy().astype(np.int64)
            codes[entity] = (entity_codes, int(entity_codes.max()) + 1)
        inner = np.concatenate(
            [
                np.random.default_rng(20261123).integers(0, 8, n_train),
                np.zeros(n_test, dtype=np.int64),
            ]
        )
        del both, aggregates, aggregate_frame, feat_train, feat_test, folds, sample, keys
        gc.collect()
        context = cls(
            root=project,
            X=X,
            y=y,
            folds=fold_values,
            ids=ids,
            codes=codes,
            inner=inner,
            n_train=n_train,
            n_test=n_test,
            base_feature_names=features + aggregate_names,
        )
        print(
            f"[context] base={len(features)} + LOO={len(aggregate_names)}; "
            f"X={X.shape} ({X.nbytes / 1e6:.1f} MB); load={time.time() - started:.1f}s",
            flush=True,
        )
        return context

    def _te_from(
        self,
        codes: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        smoothing: float,
        prior: np.ndarray,
        n_code: int,
        y_extended: np.ndarray,
    ) -> np.ndarray:
        table = np.bincount(
            codes[source] * N_CLASSES + y_extended[source],
            minlength=n_code * N_CLASSES,
        ).reshape(n_code, N_CLASSES).astype(np.float64)
        count = table.sum(axis=1)
        rate = (table + smoothing * prior[None, :]) / (count[:, None] + smoothing)
        selected = codes[target]
        return np.hstack([rate[selected], count[selected][:, None]]).astype(np.float32)

    def build_matrices(
        self,
        train_indices: np.ndarray,
        valid_indices: np.ndarray,
        *,
        include_test: bool,
        self_check: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, bool]]:
        """Bangun A/B/C dengan inner-8 TE persis seperti Fase 11."""
        started = time.time()
        train = np.asarray(train_indices, dtype=np.int64)
        valid = np.asarray(valid_indices, dtype=np.int64)
        if np.intersect1d(train, valid).size:
            raise ValueError("Train dan validasi overlap")
        if train.max() >= self.n_train or valid.max() >= self.n_train:
            raise ValueError("Indeks train/validasi model harus menunjuk data train berlabel")
        y_extended = self.y_extended
        prior = np.bincount(self.y[train], minlength=N_CLASSES) / len(train)
        output_train: list[np.ndarray] = []
        output_valid: list[np.ndarray] = []
        output_test: list[np.ndarray] = []
        for entity, smoothing in TE_ENTITIES.items():
            codes, n_code = self.codes[entity]
            output_valid.append(
                self._te_from(codes, train, valid, smoothing, prior, n_code, y_extended)
            )
            if include_test:
                output_test.append(
                    self._te_from(codes, train, self.test_indices, smoothing, prior, n_code, y_extended)
                )
            full = np.bincount(
                codes[train] * N_CLASSES + self.y[train],
                minlength=n_code * N_CLASSES,
            ).reshape(n_code, N_CLASSES).astype(np.float64)
            block = np.empty((len(train), N_CLASSES + 1), dtype=np.float32)
            inner = self.inner[train]
            for j in range(8):
                positions = np.flatnonzero(inner == j)
                selected = train[positions]
                table = full - np.bincount(
                    codes[selected] * N_CLASSES + self.y[selected],
                    minlength=n_code * N_CLASSES,
                ).reshape(n_code, N_CLASSES)
                count = table.sum(axis=1)
                rate = (table + smoothing * prior[None, :]) / (count[:, None] + smoothing)
                block[positions, :N_CLASSES] = rate[codes[selected]]
                block[positions, N_CLASSES] = count[codes[selected]]
            output_train.append(block)

        te_train = np.hstack(output_train)
        te_valid = np.hstack(output_valid)
        A = np.hstack([self.X[train], te_train])
        B = np.hstack([self.X[valid], te_valid])
        C = np.hstack([self.X[self.test_indices], np.hstack(output_test)]) if include_test else None
        checks = {"train": True, "valid": True}
        if self_check:
            checks = self._self_check_te(train, valid, prior, te_train, te_valid)
        expected_columns = len(self.model_feature_names)
        if A.shape[1] != expected_columns or B.shape[1] != expected_columns:
            raise ValueError(f"Jumlah kolom model {A.shape[1]} != {expected_columns}")
        if C is not None and C.shape[1] != expected_columns:
            raise ValueError("Jumlah kolom test tidak sesuai")
        print(
            f"[features] train={len(train):,} valid={len(valid):,} cols={A.shape[1]} "
            f"A={A.nbytes / 1e6:.0f}MB B={B.nbytes / 1e6:.0f}MB "
            f"C={C.nbytes / 1e6:.0f}MB" if C is not None else
            f"[features] train={len(train):,} valid={len(valid):,} cols={A.shape[1]} "
            f"A={A.nbytes / 1e6:.0f}MB B={B.nbytes / 1e6:.0f}MB",
            flush=True,
        )
        print(f"[features] siap dalam {time.time() - started:.1f}s; self-check={checks}", flush=True)
        return A, B, C, checks

    def _self_check_te(
        self,
        train: np.ndarray,
        valid: np.ndarray,
        prior: np.ndarray,
        te_train: np.ndarray,
        te_valid: np.ndarray,
    ) -> dict[str, bool]:
        entity = "courier_id"
        class_index = list(CLASSES).index("tertunda_operasional")
        codes, _ = self.codes[entity]
        valid_row = valid[0]
        source = train[codes[train] == codes[valid_row]]
        manual_valid = ((self.y[source] == class_index).sum() + 10.0 * prior[class_index]) / (len(source) + 10.0)
        column = list(TE_ENTITIES).index(entity) * (N_CLASSES + 1) + class_index
        train_row = train[0]
        source_train = train[(codes[train] == codes[train_row]) & (self.inner[train] != self.inner[train_row])]
        manual_train = ((self.y[source_train] == class_index).sum() + 10.0 * prior[class_index]) / (len(source_train) + 10.0)
        return {
            "valid": bool(abs(manual_valid - te_valid[0, column]) < 1e-5),
            "train": bool(abs(manual_train - te_train[0, column]) < 1e-5),
        }


def fit_predict_model(
    model_name: str,
    A: np.ndarray,
    y_train: np.ndarray,
    B: np.ndarray,
    C: np.ndarray | None,
    y_valid: np.ndarray,
    *,
    early_stopping: bool,
    n_jobs: int = 4,
) -> tuple[np.ndarray, np.ndarray | None, int, float]:
    """Fit satu model dan prediksi B/C; y_valid hanya dipakai bila parity early stopping."""
    weights = class_weight_vector(y_train, cap=3.0)
    started = time.time()
    if model_name == "lgbm":
        model = lgb.LGBMClassifier(
            n_estimators=400,
            class_weight={k: float(weights[k]) for k in range(N_CLASSES)},
            learning_rate=0.12,
            num_leaves=127,
            max_bin=127,
            min_child_samples=100,
            feature_fraction=0.6,
            bagging_fraction=0.9,
            bagging_freq=1,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=n_jobs,
            verbose=-1,
        )
        fit_kwargs = {}
        if early_stopping:
            fit_kwargs = {
                "eval_set": [(B, y_valid)],
                "eval_metric": lgb_metric,
                "callbacks": [lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
            }
        model.fit(A, y_train, **fit_kwargs)
        best_iteration = int(model.best_iteration_ or 400) if early_stopping else 400
    elif model_name == "xgb":
        callbacks = None
        if early_stopping:
            callbacks = [
                xgb.callback.EarlyStopping(
                    rounds=40,
                    metric_name="xgb_metric",
                    maximize=True,
                    save_best=True,
                )
            ]
        model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.12,
            max_depth=8,
            min_child_weight=100,
            subsample=0.9,
            colsample_bytree=0.6,
            reg_lambda=2.0,
            tree_method="hist",
            max_bin=127,
            objective="multi:softprob",
            num_class=N_CLASSES,
            eval_metric=xgb_metric,
            n_jobs=n_jobs,
            random_state=SEED,
            verbosity=0,
            callbacks=callbacks,
        )
        fit_kwargs = {"sample_weight": weights[y_train]}
        if early_stopping:
            fit_kwargs.update({"eval_set": [(B, y_valid)], "verbose": False})
        model.fit(A, y_train, **fit_kwargs)
        best_iteration = int(model.best_iteration) + 1 if early_stopping else 400
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")
    valid_probabilities = model.predict_proba(B).astype(np.float32)
    test_probabilities = model.predict_proba(C).astype(np.float32) if C is not None else None
    elapsed = time.time() - started
    print(
        f"[model:{model_name}] best_iter={best_iteration}; fit+predict={elapsed:.1f}s; "
        f"early_stopping={early_stopping}; n_jobs={n_jobs}",
        flush=True,
    )
    return valid_probabilities, test_probabilities, best_iteration, elapsed
