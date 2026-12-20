CREATE TABLE source (
    sha256 TEXT PRIMARY KEY NOT NULL,
    total_rows INTEGER NOT NULL
);

CREATE TABLE patients (
    metabric_id TEXT PRIMARY KEY NOT NULL,
    followup_end_day INTEGER NOT NULL CHECK (followup_end_day > 0),
    stage INTEGER,
    histology TEXT,
    age_at_diagnosis REAL,
    er_status TEXT,
    tumor_size_mm REAL,
    positive_nodes INTEGER,
    grade INTEGER
);

CREATE TABLE events (
    metabric_id TEXT NOT NULL REFERENCES patients (metabric_id),
    kind TEXT NOT NULL CHECK (kind IN ('local', 'distant', 'death')),
    day INTEGER NOT NULL CHECK (day > 0),
    PRIMARY KEY (metabric_id, kind)
);

CREATE VIEW history_days AS
SELECT
    patients.metabric_id,
    patients.followup_end_day,
    MAX(CASE WHEN events.kind = 'local' THEN events.day END) AS local_day,
    MAX(CASE WHEN events.kind = 'distant' THEN events.day END) AS distant_day,
    MAX(CASE WHEN events.kind = 'death' THEN events.day END) AS death_day
FROM patients
LEFT JOIN events ON patients.metabric_id = events.metabric_id
GROUP BY patients.metabric_id, patients.followup_end_day;

CREATE VIEW first_outcomes AS
SELECT
    metabric_id,
    CASE
        WHEN local_day = distant_day THEN 'local_and_distant_same_day'
        WHEN local_day IS NOT NULL AND (distant_day IS NULL OR local_day < distant_day)
            THEN 'local'
        WHEN distant_day IS NOT NULL THEN 'distant'
        WHEN death_day IS NOT NULL THEN 'death'
        ELSE 'censored'
    END AS outcome,
    CASE
        WHEN local_day IS NOT NULL AND (distant_day IS NULL OR local_day <= distant_day)
            THEN local_day
        ELSE COALESCE(distant_day, followup_end_day)
    END AS time_days
FROM history_days;

CREATE VIEW distant_paths AS
SELECT
    metabric_id,
    CASE
        WHEN local_day = distant_day THEN 'local_and_distant_same_day'
        WHEN local_day < distant_day THEN 'distant_after_local'
        WHEN distant_day IS NOT NULL THEN 'distant'
        WHEN death_day IS NOT NULL THEN 'death'
        ELSE 'censored'
    END AS outcome,
    COALESCE(distant_day, death_day, followup_end_day) AS time_days
FROM history_days;

CREATE VIEW outcomes_after_local AS
SELECT
    metabric_id,
    CASE
        WHEN distant_day IS NOT NULL THEN 'distant'
        WHEN death_day IS NOT NULL THEN 'death'
        ELSE 'censored'
    END AS outcome,
    COALESCE(distant_day, followup_end_day) - local_day AS time_days
FROM history_days
WHERE local_day IS NOT NULL AND (distant_day IS NULL OR local_day < distant_day);
