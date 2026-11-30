
def generate_customer_reply(category, shipment_details=None):

    if category == "shipment_tracking":

        if not shipment_details:
            return (
                "We could not locate your shipment using "
                "the provided AWB number. Please verify "
                "the number and contact our support team."
            )

        return (
            f"Dear Customer,\n\n"
            f"Thank you for contacting our cargo team.\n\n"
            f"Your shipment {shipment_details['awb_number']} "
            f"is currently {shipment_details['shipment_status']}.\n\n"
            f"Origin: {shipment_details['origin']}\n"
            f"Destination: {shipment_details['destination']}\n"
            f"Expected delivery: "
            f"{shipment_details['expected_delivery']}\n\n"
            f"Thank you for choosing our cargo services."
        )

    if category == "cargo_delay_complaint":

        if shipment_details:
            return (
                f"Dear Customer,\n\n"
                f"We apologize for the inconvenience.\n\n"
                f"We have received your complaint regarding "
                f"shipment {shipment_details['awb_number']}.\n\n"
                f"Current recorded shipment status: "
                f"{shipment_details['shipment_status']}.\n\n"
                f"Our operations team needs to review "
                f"this delay. We will provide an update "
                f"after verification.\n\n"
                f"Thank you for your patience."
            )

        return (
            "Dear Customer,\n\n"
            "We apologize for the inconvenience. "
            "Please provide your AWB number so that "
            "our team can investigate your shipment."
        )

    if category == "booking_request":
        return (
            "Dear Customer,\n\n"
            "Thank you for your booking enquiry. "
            "Our cargo team will review your request "
            "and contact you with the next steps."
        )

    if category == "documentation_issue":
        return (
            "Dear Customer,\n\n"
            "Thank you for informing us about the "
            "documentation issue. Our team will review "
            "your request and advise you accordingly."
        )

    return (
        "Dear Customer,\n\n"
        "Thank you for contacting us. "
        "Our customer support team will review "
        "your enquiry and respond shortly."
    )
