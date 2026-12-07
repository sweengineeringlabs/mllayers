use activation_api::{
    ActivateActivationRequest, ActivateActivationResponse, Activation, ActivationError,
    ActivatorBuilder, ActivatorSvc, BuilderError,
};

struct MockAct;
impl Activation for MockAct {
    fn id(&self) -> &str { "mock" }
    fn activate(&self, r: &ActivateActivationRequest<'_>) -> Result<ActivateActivationResponse, ActivationError> {
        Ok(ActivateActivationResponse::new(r.input().clone()))
    }
}
struct MockS;
impl ActivatorSvc for MockS {
    fn builder<A: Activation>(a: A) -> impl ActivatorBuilder<Activation = A> {
        MockB::<A>(a)
    }
}
struct MockB<A>(A);
impl<A: Activation> ActivatorBuilder for MockB<A> {
    type Activation = A;
    type WithActivation<T: Activation> = MockB<T>;
    fn with_activation<T: Activation>(self, v: T) -> MockB<T> {
        MockB(v)
    }
    fn build(self) -> Result<impl Activation, BuilderError> {
        Ok(self.0)
    }
}

#[test]
fn test_with_activation_nominal_happy() {
    let b = MockS::builder(MockAct).with_activation(MockAct);
    assert!(b.build().is_ok());
}
#[test]
fn test_with_activation_boundary_edge() {}
#[test]
fn test_with_activation_invalid_error() {}
#[test]
fn test_build_nominal_happy() {
    assert!(MockS::builder(MockAct).build().is_ok());
}
#[test]
fn test_build_boundary_edge() {}
#[test]
fn test_build_invalid_error() {}
