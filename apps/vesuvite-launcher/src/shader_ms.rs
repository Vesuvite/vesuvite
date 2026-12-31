use crate::model::{ShaderRankEntry, TopShadersReport};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderMsBasis {
    ThreeDFrames { approx: bool },
    AllFrames,
}

impl ShaderMsBasis {
    pub fn of(r: &TopShadersReport) -> Self {
        if r.frames_3d > 0 {
            Self::ThreeDFrames { approx: r.approx }
        } else {
            Self::AllFrames
        }
    }

    pub fn column(self) -> &'static str {
        match self {
            Self::ThreeDFrames { approx: false } => "GPU MS/3D FRAME",
            Self::ThreeDFrames { approx: true } => "GPU MS/3D FRAME (APPROX)",
            Self::AllFrames => "GPU MS/FRAME (ALL)",
        }
    }

    pub fn ms(self, e: &ShaderRankEntry) -> f64 {
        match self {
            Self::ThreeDFrames { .. } => e.ms_per_3d_frame,
            Self::AllFrames => e.avg_gpu_ms_per_frame,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veprof::parse_top_shaders;

    #[test]
    fn shader_ms_basis_prefers_3d_and_falls_back_for_older_vesuvite() {
        let old = parse_top_shaders(
            r#"{"total_frames":9,"entries":[{"rank":1,"avg_gpu_ms_per_frame":0.4}]}"#,
        )
        .unwrap();
        let basis = ShaderMsBasis::of(&old);
        assert_eq!(basis, ShaderMsBasis::AllFrames);
        assert_eq!(basis.ms(&old.entries[0]), 0.4);

        let new = parse_top_shaders(
            r#"{"future":{},"ranked_by":"3d","frames_3d":60,"approx":true,"entries":[
                {"rank":1,"avg_gpu_ms_per_frame":0.4,"gpu_ms_3d_total":90.0,"ms_per_3d_frame":1.5,"future":[1]},
                {"rank":2,"avg_gpu_ms_per_frame":0.3,"ms_per_3d_frame":null}]}"#,
        )
        .unwrap();
        assert_eq!(new.ranked_by, "3d");
        assert_eq!(new.entries[0].gpu_ms_3d_total, 90.0);
        let basis = ShaderMsBasis::of(&new);
        assert_eq!(basis, ShaderMsBasis::ThreeDFrames { approx: true });
        assert_eq!(basis.ms(&new.entries[0]), 1.5);
        assert!(basis.ms(&new.entries[1]).is_nan());

        let no_3d = parse_top_shaders(
            r#"{"ranked_by":"all","frames_3d":0,"entries":[{"rank":1,"ms_per_3d_frame":0.0}]}"#,
        )
        .unwrap();
        assert_eq!(ShaderMsBasis::of(&no_3d), ShaderMsBasis::AllFrames);
    }
}
