-- Phase 1: Optional season tags on wardrobe_items for structured RAG filtering
ALTER TABLE wardrobe_items
  ADD COLUMN IF NOT EXISTS season TEXT[] DEFAULT '{}';

-- Phase 3 & 4: Feedback log for personalization & offline evaluation
CREATE TABLE IF NOT EXISTS outfit_feedback (
  id SERIAL PRIMARY KEY,
  user_id INT NULL,                        -- ready for auth / user isolation
  outfit_id INT NULL,                      -- optional link to saved_outfits
  garment_ids INT[] NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('like', 'dislike', 'save', 'worn', 'replace')),
  context_query TEXT DEFAULT '',
  replaced_item_id INT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Phase 3: Lightweight learned preference profile (recomputed from feedback)
CREATE TABLE IF NOT EXISTS user_preference_profiles (
  id SERIAL PRIMARY KEY,
  user_id INT NULL UNIQUE,
  color_weights JSONB DEFAULT '{}'::jsonb,
  tag_weights JSONB DEFAULT '{}'::jsonb,
  fit_weights JSONB DEFAULT '{}'::jsonb,
  positive_centroid vector(384) NULL,
  negative_centroid vector(384) NULL,
  feedback_count INT DEFAULT 0,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
