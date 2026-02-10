CREATE TABLE IF NOT EXISTS mdl_local_emotions_log (
    id BIGINT(10) UNSIGNED NOT NULL AUTO_INCREMENT,
    userid BIGINT(10) UNSIGNED NOT NULL COMMENT 'ID del usuario',
    emotion VARCHAR(50) NOT NULL COMMENT 'Emoción detectada',
    confidence DECIMAL(5,4) NOT NULL COMMENT 'Nivel de confianza 0-1',
    timecreated BIGINT(10) UNSIGNED NOT NULL COMMENT 'Timestamp UNIX',
    
    PRIMARY KEY (id),
    
    CONSTRAINT fk_emotions_userid 
        FOREIGN KEY (userid) 
        REFERENCES mdl_user(id) 
        ON DELETE CASCADE 
        ON UPDATE CASCADE,
    
    CONSTRAINT chk_emotion 
        CHECK (emotion IN ('Aburrido', 'Concentrado', 'Confundido', 'Frustrado')),
    
    CONSTRAINT chk_confidence 
        CHECK (confidence >= 0.0000 AND confidence <= 1.0000),
    
    INDEX userid_idx (userid),
    INDEX timecreated_idx (timecreated)
    
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;