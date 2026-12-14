#pragma once

#include "KalmanFilterBase.hpp"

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

    template <typename T>
    void Predict(const T& transitionModel) {
        Base::mStateVector = transitionModel.TransitionState(Base::mStateVector);
        Base::mErrorCovarianceMatrix = transitionModel.jacobian * Base::mErrorCovarianceMatrix *
                                           transitionModel.jacobian.transpose() +
                                       Base::mProcessNoiseMatrix;
    }
};