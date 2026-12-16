#pragma once

#include "KalmanFilterBase.hpp"

template <typename Model, typename Scalar, int StateDim, typename StateType>
concept TransitionModel = requires(const Model& model, const StateType& state) {
    { model.TransitionState(state) } -> std::same_as<StateType>;

    model.Jacobian;
    requires !std::is_pointer_v<std::remove_cvref_t<decltype(model.Jacobian)>>;
    requires std::same_as<typename std::remove_cvref_t<decltype(model.Jacobian)>::Scalar, Scalar>;
    requires(std::remove_cvref_t<decltype(model.Jacobian)>::RowsAtCompileTime == StateDim);
    requires(std::remove_cvref_t<decltype(model.Jacobian)>::ColsAtCompileTime == StateDim);
};

template <typename ScalarType, int StateDimension>
class ExtendedKalmanFilter
    : public KalmanFilterBase<ExtendedKalmanFilter<ScalarType, StateDimension>, ScalarType,
                              StateDimension> {
  public:
    using Base = KalmanFilterBase<ExtendedKalmanFilter<ScalarType, StateDimension>, ScalarType,
                                  StateDimension>;
    using typename Base::StateSpaceMatrix;
    using typename Base::StateSpaceVector;

    ExtendedKalmanFilter(const StateSpaceVector& stateVector,
                         const StateSpaceMatrix& errorCovarianceMatrix,
                         const StateSpaceMatrix& processNoiseMatrix)
        : Base(stateVector, errorCovarianceMatrix, processNoiseMatrix) {}

    template <TransitionModel<ScalarType, StateDimension, StateSpaceVector> Model>
    void Predict(const Model& transitionModel) {
        Base::mStateVector = transitionModel.TransitionState(Base::mStateVector);
        Base::mErrorCovarianceMatrix = transitionModel.Jacobian * Base::mErrorCovarianceMatrix *
                                           transitionModel.Jacobian.transpose() +
                                       Base::mProcessNoiseMatrix;
    }
};