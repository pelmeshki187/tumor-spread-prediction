CREATE TABLE IF NOT EXISTS studies (
    study_id TEXT PRIMARY KEY NOT NULL,
    patient_id TEXT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK(length(source_sha256)=64),
    UNIQUE(patient_id, source_sha256)
);
CREATE TABLE IF NOT EXISTS series (
    uid TEXT PRIMARY KEY NOT NULL,
    study_id TEXT NOT NULL REFERENCES studies,
    phase TEXT NOT NULL,
    UNIQUE(uid, study_id)
);
CREATE TABLE IF NOT EXISTS masks (
    mask_id TEXT PRIMARY KEY NOT NULL,
    study_id TEXT NOT NULL,
    series_uid TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    sha256 TEXT NOT NULL CHECK(length(sha256)=64),
    FOREIGN KEY(series_uid, study_id) REFERENCES series(uid, study_id),
    UNIQUE(mask_id, study_id)
);
CREATE TABLE IF NOT EXISTS features (
    feature_id TEXT PRIMARY KEY NOT NULL,
    study_id TEXT NOT NULL REFERENCES studies,
    mask_id TEXT,
    origin TEXT NOT NULL,
    values_json TEXT NOT NULL CHECK(json_valid(values_json)),
    FOREIGN KEY(mask_id, study_id) REFERENCES masks(mask_id, study_id),
    UNIQUE(feature_id, study_id)
);
CREATE TABLE IF NOT EXISTS splits (
    experiment TEXT NOT NULL,
    study_id TEXT NOT NULL REFERENCES studies,
    fold INTEGER NOT NULL,
    PRIMARY KEY(experiment, study_id),
    UNIQUE(experiment, study_id, fold)
);
CREATE TABLE IF NOT EXISTS models (
    experiment TEXT NOT NULL,
    name TEXT NOT NULL,
    held_out INTEGER NOT NULL,
    checkpoint TEXT NOT NULL CHECK(json_valid(checkpoint)),
    PRIMARY KEY(experiment, name, held_out)
);
CREATE TABLE IF NOT EXISTS predictions (
    experiment TEXT NOT NULL,
    name TEXT NOT NULL,
    fold INTEGER NOT NULL,
    study_id TEXT NOT NULL,
    feature_id TEXT NOT NULL,
    horizon_days REAL NOT NULL CHECK(horizon_days>0),
    risk REAL NOT NULL CHECK(risk BETWEEN 0 AND 1),
    PRIMARY KEY(experiment, name, study_id, horizon_days),
    FOREIGN KEY(experiment, name, fold) REFERENCES models,
    FOREIGN KEY(experiment, study_id, fold) REFERENCES splits(experiment, study_id, fold),
    FOREIGN KEY(feature_id, study_id) REFERENCES features(feature_id, study_id)
);
CREATE VIEW IF NOT EXISTS prediction_inputs AS
SELECT p.*, s.patient_id, s.source_sha256, f.origin, f.values_json,
       m.series_uid, m.sha256 AS mask_sha256, v.checkpoint
FROM predictions p JOIN studies s USING(study_id)
JOIN features f USING(feature_id, study_id)
LEFT JOIN masks m USING(mask_id, study_id)
JOIN models v ON v.experiment=p.experiment AND v.name=p.name AND v.held_out=p.fold;
