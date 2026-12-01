-- Sealed blind handover of model versions. A gate holds one unopened batch of
-- completed tickets that neither version has ever learned from.
CREATE TABLE version_gates (
    id uuid PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    dataset_sha256 char(64) NOT NULL UNIQUE,
    training_dataset_id uuid NOT NULL REFERENCES datasets(id),
    candidate_version text NOT NULL,
    incumbent_version text NOT NULL,
    thresholds jsonb NOT NULL,
    -- Frozen at open so both roles fit on the same tickets and score the same
    -- blind set, regardless of submission order.
    plan jsonb NOT NULL,
    candidate_run_id uuid UNIQUE REFERENCES runs(id),
    incumbent_run_id uuid UNIQUE REFERENCES runs(id),
    state text NOT NULL DEFAULT 'collecting' CHECK (state IN ('collecting','revealed')),
    result jsonb,
    revealed_at timestamptz,
    review_verdict text CHECK (review_verdict IN ('approve','reject')),
    review_note text CHECK (review_note IS NULL OR char_length(review_note) BETWEEN 8 AND 600),
    reviewed_by uuid REFERENCES users(id),
    reviewed_at timestamptz,
    outcome text CHECK (outcome IN ('took_over','retained_blind_result','rejected')),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (candidate_version <> incumbent_version),
    CHECK ((state = 'revealed') = (revealed_at IS NOT NULL)),
    CHECK ((state = 'revealed') = (result IS NOT NULL)),
    CHECK ((review_verdict IS NULL) = (reviewed_at IS NULL)),
    CHECK (outcome IS NULL OR review_verdict IS NOT NULL)
);

ALTER TABLE runs ADD COLUMN model_version text;
ALTER TABLE runs ADD COLUMN predictions_digest char(64);
ALTER TABLE runs ADD COLUMN gate_id uuid REFERENCES version_gates(id);
ALTER TABLE runs ADD COLUMN gate_role text CHECK (gate_role IN ('candidate','incumbent'));
CREATE UNIQUE INDEX run_gate_role ON runs (gate_id, gate_role) WHERE gate_id IS NOT NULL;

-- Objects a fitted model learned from. A ticket reissued for one of them is
-- recognised by fingerprint and kept out of every blind comparison.
CREATE TABLE run_training_items (
    run_id uuid NOT NULL REFERENCES runs(id),
    item_id text NOT NULL,
    item_fingerprint char(64) NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE INDEX run_training_item_fingerprint ON run_training_items (item_fingerprint);

-- Tickets scored inside a not-yet-revealed comparison. They may not train a
-- model, nor appear in another comparison, until the outcome is opened.
CREATE TABLE gate_test_items (
    gate_id uuid NOT NULL REFERENCES version_gates(id),
    item_id text NOT NULL,
    item_fingerprint char(64) NOT NULL,
    PRIMARY KEY (gate_id, item_id)
);
CREATE INDEX gate_test_item_fingerprint ON gate_test_items (item_fingerprint);

-- One sealed prediction set per role. A retry never replaces it.
CREATE TABLE version_submissions (
    gate_id uuid NOT NULL REFERENCES version_gates(id),
    role text NOT NULL CHECK (role IN ('candidate','incumbent')),
    run_id uuid NOT NULL UNIQUE REFERENCES runs(id),
    predictions_digest char(64) NOT NULL,
    submitted_by uuid NOT NULL REFERENCES users(id),
    submitted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (gate_id, role)
);

-- A revealed item is closed to every later blind test and open for training.
CREATE TABLE revealed_receipts (
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    gate_id uuid NOT NULL REFERENCES version_gates(id),
    item_id text NOT NULL,
    item_fingerprint char(64) NOT NULL,
    outcomes jsonb NOT NULL,
    revealed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_id, item_id)
);
CREATE INDEX revealed_receipt_fingerprint ON revealed_receipts (item_fingerprint);

-- A batch whose outcomes were opened, kept so the same rows under a new name
-- cannot pose as fresh test data.
CREATE TABLE revealed_datasets (
    dataset_id uuid PRIMARY KEY REFERENCES datasets(id),
    dataset_sha256 char(64) NOT NULL UNIQUE,
    gate_id uuid NOT NULL REFERENCES version_gates(id),
    revealed_at timestamptz NOT NULL DEFAULT now()
);

-- Serving versions. The first approval hands over scoring. A second approval
-- on the same opened batch keeps its blind result and needs a fresh batch.
CREATE TABLE model_versions (
    id uuid PRIMARY KEY,
    version text NOT NULL UNIQUE,
    status text NOT NULL CHECK (status IN ('serving','retired')),
    source text NOT NULL CHECK (source IN ('baseline','gate')),
    serving_run_id uuid REFERENCES runs(id),
    gate_id uuid UNIQUE REFERENCES version_gates(id),
    dataset_id uuid REFERENCES datasets(id),
    approved_by uuid REFERENCES users(id),
    approved_at timestamptz NOT NULL DEFAULT now(),
    retired_at timestamptz,
    CHECK ((status = 'retired') = (retired_at IS NOT NULL)),
    CHECK ((source = 'gate') = (gate_id IS NOT NULL))
);
CREATE UNIQUE INDEX model_version_single_serving ON model_versions (status) WHERE status = 'serving';
