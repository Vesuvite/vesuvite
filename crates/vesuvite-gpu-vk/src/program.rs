//! The driver's handle of a program, as a bind takes it.

use ash::vk::{self, Handle as _};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Program {
    Pipeline(vk::Pipeline),
    /// A compute stage as a shader object.
    Object(vk::ShaderEXT),
}

impl Program {
    pub fn is_null(self) -> bool {
        self.as_raw() == 0
    }

    pub fn as_raw(self) -> u64 {
        match self {
            Self::Pipeline(p) => p.as_raw(),
            Self::Object(s) => s.as_raw(),
        }
    }

    pub(crate) fn object_type(self) -> vk::ObjectType {
        match self {
            Self::Pipeline(_) => vk::ObjectType::PIPELINE,
            Self::Object(_) => vk::ObjectType::SHADER_EXT,
        }
    }

    /// The pipeline handle of a graphics library or a linked pipeline, which are never objects.
    pub(crate) fn pipeline(self) -> vk::Pipeline {
        match self {
            Self::Pipeline(p) => p,
            Self::Object(s) => unreachable!("{s:?} is a compute shader object, not a graphics pipeline"),
        }
    }
}

impl From<vk::Pipeline> for Program {
    fn from(p: vk::Pipeline) -> Self {
        Self::Pipeline(p)
    }
}
