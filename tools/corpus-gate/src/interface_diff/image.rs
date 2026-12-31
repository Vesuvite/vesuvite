//! Takes an image instruction apart into an [`Image`].
use super::eval::Lane;
use super::module::{ImageType, NotFollowed, Shape, Type, stop};
use super::value::{Handle, Pointer, PointerPlace, Value};
use super::world::{Access, Image, World};
use vesuvite_shader::emit_spirv::types::{img_op, op};

/// Image operands without a value.
const FLAGS: u32 = img_op::NON_PRIVATE_TEXEL | img_op::VOLATILE_TEXEL | img_op::SIGN_EXTEND | img_op::ZERO_EXTEND;
/// Image operands with one value.
const SINGLE: u32 = img_op::BIAS
    | img_op::LOD
    | img_op::CONST_OFFSET
    | img_op::OFFSET
    | img_op::CONST_OFFSETS
    | img_op::SAMPLE
    | img_op::MIN_LOD
    | img_op::MAKE_TEXEL_AVAILABLE
    | img_op::MAKE_TEXEL_VISIBLE;

impl<W: World + ?Sized> Lane<'_, W> {
    fn image_type(&self, handle: Handle) -> Result<ImageType, NotFollowed> {
        match self.m.ty(handle.ty)? {
            Type::Image(ty) => Ok(*ty),
            other => stop(format!("an image that is {other:?}"), handle.ty),
        }
    }

    /// The image `id` holds, with its sampler.
    fn image_value(&self, id: u32) -> Result<Image, NotFollowed> {
        let (image, sampler) = match self.value(id)? {
            Value::Image(image) => (*image, None),
            Value::SampledImage { image, sampler } => (*image, Some((sampler.view, sampler.non_uniform))),
            other => return stop(format!("an image instruction on {other:?}"), id),
        };
        Ok(Image {
            view: image.view,
            ty: self.image_type(image)?,
            marked: image.non_uniform,
            sampler,
            coordinates: Vec::new(),
            coordinate_type: None,
            reference: None,
            component: None,
            texel: Vec::new(),
            operands: Vec::new(),
        })
    }

    fn coordinates(&self, image: &mut Image, id: u32) -> Result<(), NotFollowed> {
        image.coordinates = self.numbers(id)?;
        image.coordinate_type = Some(self.m.num_of(id)?);
        Ok(())
    }

    fn image_operands(&self, image: &mut Image, rest: &[u32]) -> Result<(), NotFollowed> {
        let Some((&mask, mut ids)) = rest.split_first() else { return Ok(()) };
        for bit in (0..32).map(|b| 1 << b).filter(|b| mask & b != 0) {
            let count = match bit {
                img_op::GRAD => 2,
                b if b & SINGLE != 0 => 1,
                b if b & FLAGS != 0 => 0,
                b => return stop(format!("the image operand {b:#x}"), 0),
            };
            if ids.len() < count {
                return stop("an image operand without its value", 0);
            }
            let (own, rest) = ids.split_at(count);
            ids = rest;
            let mut values = Vec::new();
            for &id in own {
                match self.value(id)? {
                    Value::Many(parts) => {
                        for part in parts {
                            values.extend_from_slice(part.numbers(&mut [0]).unwrap_or(&[]));
                        }
                    }
                    _ => values.extend(self.numbers(id)?),
                }
            }
            // Memory rules between lanes, which one lane cannot break.
            if bit & (img_op::MAKE_TEXEL_AVAILABLE | img_op::MAKE_TEXEL_VISIBLE | img_op::NON_PRIVATE_TEXEL | img_op::VOLATILE_TEXEL) == 0 {
                image.operands.push((bit, values));
            }
        }
        if ids.is_empty() { Ok(()) } else { stop("more image operands than their mask names", 0) }
    }

    /// Samples, fetches, reads, writes and queries.
    pub(super) fn image_instruction(&mut self, at: usize, code: u16, a: &[u32]) -> Result<Value, NotFollowed> {
        let write = code == op::IMAGE_WRITE;
        let (id, on) = if write { (0, a[0]) } else { (a[1], a[2]) };
        let mut image = self.image_value(on)?;
        let mut rest = if write { &a[1..] } else { &a[3..] };
        let mut next = || {
            let (&id, tail) = rest.split_first().ok_or_else(|| NotFollowed { what: "an image instruction cut short".to_string(), id })?;
            rest = tail;
            Ok::<u32, NotFollowed>(id)
        };
        match code {
            op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_LEVELS | op::IMAGE_QUERY_SAMPLES => {}
            op::IMAGE_QUERY_SIZE_LOD => image.operands.push((img_op::LOD, self.numbers(next()?)?)),
            _ => {
                let id = next()?;
                self.coordinates(&mut image, id)?;
            }
        }
        match code {
            op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD | op::IMAGE_DREF_GATHER => {
                image.reference = Some(self.scalar(next()?)?);
            }
            op::IMAGE_GATHER => image.component = Some(self.scalar(next()?)?),
            op::IMAGE_WRITE => image.texel = self.numbers(next()?)?,
            _ => {}
        }
        self.image_operands(&mut image, rest)?;
        let access = Access { inst: at as u32, id, op: code, non_uniform: self.m.non_uniform(on) };
        if write {
            if !self.helper {
                self.world.image(&access, &image, image.ty.texel);
            }
            return Ok(Value::Unset);
        }
        let Shape { num, count } = self.m.shape(a[0])?;
        let texel = self.world.image(&access, &image, num).map(|x| x & num.mask());
        Ok(count.map_or(Value::Bits(texel[0]), |n| Value::vector(&texel[..n as usize])))
    }

    /// `OpImageTexelPointer`: the texel an atomic goes to.
    pub(super) fn texel_pointer(&self, a: &[u32]) -> Result<Value, NotFollowed> {
        let &[_, id, image, coordinates, sample] = a else { return stop("a malformed texel pointer", 0) };
        let Value::Pointer(Pointer { place: PointerPlace::Descriptor { view, picked: true }, to }) = self.value(image)? else {
            return stop("a texel of no image", id);
        };
        let handle = Handle { view: *view, non_uniform: self.m.non_uniform(image), ty: *to };
        let ty = self.image_type(handle)?;
        let mut texel = Image {
            view: *view,
            ty,
            marked: handle.non_uniform,
            sampler: None,
            coordinates: Vec::new(),
            coordinate_type: None,
            reference: None,
            component: None,
            texel: Vec::new(),
            operands: Vec::new(),
        };
        self.coordinates(&mut texel, coordinates)?;
        if ty.multisampled {
            texel.operands.push((img_op::SAMPLE, vec![self.scalar(sample)?]));
        }
        Ok(Value::Pointer(Pointer { place: PointerPlace::Texel(Box::new(texel)), to: self.pointee(a[0])? }))
    }
}
